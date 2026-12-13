import logging

import ray

from slime.ray.placement_group import create_placement_groups, create_rollout_manager, create_training_models
from slime.utils.arguments import parse_args
from slime.utils.local_metrics import measure_phase
from slime.utils.logging_utils import configure_logger, finish_tracking, init_tracking
from slime.utils.misc import should_run_periodic_action


def train(args):
    configure_logger()

    # allocate the GPUs
    pgs = create_placement_groups(args)
    init_tracking(args)

    rollout_manager = None
    try:
        # Resolve epoch-based training lengths before model creation.
        rollout_manager, num_rollout_per_epoch = create_rollout_manager(args, pgs["rollout"])
        _train(args, pgs, rollout_manager, num_rollout_per_epoch)
    except BaseException:
        try:
            # Match the async driver's bounded wait without cancelling tools.
            _finish(args, rollout_manager, timeout=40)
        except Exception:
            logging.getLogger(__name__).exception("Cleanup failed after training error")
        raise
    _finish(args, rollout_manager)


def _finish(args, rollout_manager, *, timeout=None):
    try:
        if rollout_manager is not None:
            disposal = rollout_manager.dispose.remote()
            if timeout is None:
                ray.get(disposal)
            else:
                ray.get(disposal, timeout=timeout)
    finally:
        finish_tracking(args)


def _train(args, pgs, rollout_manager, num_rollout_per_epoch):
    release_train = args.release_train

    actor_model, critic_model = create_training_models(args, pgs, rollout_manager)

    if args.offload_rollout and not release_train:
        ray.get(rollout_manager.onload_weights.remote())

    # Always push actor weights to rollout once weights are loaded.
    with measure_phase("initial_weight_publish", args.start_rollout_id):
        actor_model.update_weights()

    if args.check_weight_update_equal:
        ray.get(rollout_manager.check_weights.remote(action="compare"))

    if args.offload_rollout:
        ray.get(rollout_manager.onload_kv.remote())

    # special case for eval-only
    if args.num_rollout == 0 and args.eval_interval is not None:
        ray.get(rollout_manager.eval.remote(rollout_id=0))

    def offload_train(actor_trains_this_step):
        # Each model auto-offloads after train() when offload_train is set,
        # so we only need clear_memory for the non-offload case.
        if not args.offload_train:
            if not args.use_critic or actor_trains_this_step:
                actor_model.clear_memory()
            else:
                critic_model.clear_memory()

    # train loop.
    for rollout_id in range(args.start_rollout_id, args.num_rollout):
        if args.eval_interval is not None and rollout_id == 0 and not args.skip_eval_before_train:
            ray.get(rollout_manager.eval.remote(rollout_id))

        with measure_phase("rollout_wait", rollout_id):
            rollout_data_ref = ray.get(rollout_manager.generate.remote(rollout_id))

        if args.offload_rollout:
            ray.get(rollout_manager.offload.remote())

        if release_train:
            actor_model.create()

        actor_trains = (not args.use_critic) or rollout_id >= args.num_critic_only_steps
        if args.use_critic:
            value_refs = critic_model.async_train(rollout_id, rollout_data_ref)
            if actor_trains:
                ray.get(actor_model.async_train(rollout_id, rollout_data_ref, external_data=value_refs))
            else:
                ray.get(value_refs)
        else:
            ray.get(actor_model.async_train(rollout_id, rollout_data_ref))

        if release_train or should_run_periodic_action(rollout_id, args.save_interval, num_rollout_per_epoch, args.num_rollout):
            with measure_phase("checkpoint", rollout_id):
                force_sync = release_train or args.rollout_global_dataset or rollout_id == args.num_rollout - 1
                if actor_trains:
                    actor_model.save_model(rollout_id, force_sync=force_sync)
                if args.use_critic:
                    critic_model.save_model(rollout_id, force_sync=force_sync)
                if args.rollout_global_dataset:
                    ray.get(rollout_manager.save.remote(rollout_id))

        offload_train(actor_trains)
        if args.offload_rollout and not release_train:
            ray.get(rollout_manager.onload_weights.remote())
        with measure_phase("weight_publish", rollout_id):
            actor_model.update_weights()

        if args.offload_rollout:
            ray.get(rollout_manager.onload_kv.remote())

        if should_run_periodic_action(rollout_id, args.eval_interval, num_rollout_per_epoch):
            ray.get(rollout_manager.eval.remote(rollout_id))


if __name__ == "__main__":
    args = parse_args()
    train(args)
