import logging

import ray

from slime.ray.placement_group import create_placement_groups, create_rollout_manager, create_training_models
from slime.rollout.bounded import is_sp_partial_rollout
from slime.utils.arguments import parse_args
from slime.utils.local_metrics import measure_phase
from slime.utils.logging_utils import configure_logger, finish_tracking, init_tracking
from slime.utils.misc import should_run_periodic_action


# The framework supports other asynchronous approaches such as fully async (which is shown in examples/full_async).
def train(args):
    if is_sp_partial_rollout(args):
        raise ValueError("Use train.py for bounded partial rollout; the worker already prefetches live groups")
    assert not args.colocate, "Colocation is not supported for async training."
    if getattr(args, "actor_lora_sync", None) == "adapter":
        raise ValueError("Async training requires merged LoRA weight synchronization")
    configure_logger()
    # allocate the GPUs
    pgs = create_placement_groups(args)
    init_tracking(args)

    rollout_manager = None
    try:
        # The rollout manager resolves epoch-based training lengths before model creation.
        rollout_manager, num_rollout_per_epoch = create_rollout_manager(args, pgs["rollout"])
        _train(args, pgs, rollout_manager, num_rollout_per_epoch)
    except BaseException:
        try:
            # Queue disposal behind any live generation. Bound the driver's wait, never cancel tools.
            # The continuous worker itself allows 35 seconds to drain.
            _finish(args, rollout_manager, timeout=40)
        except Exception:
            logging.getLogger(__name__).exception("Async cleanup failed after training error")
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
    # create the actor and critic models
    actor_model, critic_model = create_training_models(args, pgs, rollout_manager)

    if (
        args.start_rollout_id < args.num_rollout
        and (getattr(args, "loss_type", None) == "policy_loss" or getattr(args, "keep_old_actor", False))
        and not any(getattr(args, key, False) for key in ("use_rollout_logprobs", "use_tis", "debug_rollout_only"))
    ):
        logging.getLogger(__name__).warning(
            "Async policy updates use an actor snapshot without behavior correction. "
            "Even --keep-old-actor cannot track every prefetched or resumed policy. "
            "For captured token probabilities use --use-rollout-logprobs or, for decoupled correction, --use-tis."
        )

    # Always push actor weights to rollout once weights are loaded.
    with measure_phase("initial_weight_publish", args.start_rollout_id):
        actor_model.update_weights()

    if args.check_weight_update_equal:
        ray.get(rollout_manager.check_weights.remote(action="compare"))

    # Match the synchronous entry point for held-out baselines and evaluation-only runs.
    if args.eval_interval is not None and (
        args.num_rollout == 0 or (args.start_rollout_id == 0 and not args.skip_eval_before_train)
    ):
        ray.get(rollout_manager.eval.remote(0))

    # The publication barrier may have already resolved the next batch.
    # Keep that result and release the outer ObjectRef after a single get.
    pending = None
    missing = object()
    prepared = missing
    for rollout_id in range(args.start_rollout_id, args.num_rollout):
        save_checkpoint = release_train or should_run_periodic_action(
            rollout_id, args.save_interval, num_rollout_per_epoch, args.num_rollout
        )
        save_dataset = save_checkpoint and args.rollout_global_dataset
        if prepared is missing:
            with measure_phase("rollout_wait", rollout_id):
                if pending is None:
                    pending = rollout_manager.generate.remote(rollout_id)
                prepared = ray.get(pending)
        rollout_data_curr_ref, prepared, pending = prepared, missing, None

        # Start the next rollout early.
        if rollout_id + 1 < args.num_rollout and not save_dataset:
            pending = rollout_manager.generate.remote(rollout_id + 1)

        if release_train:
            actor_model.create()

        actor_trains = (not args.use_critic) or rollout_id >= args.num_critic_only_steps
        if args.use_critic:
            value_refs = critic_model.async_train(rollout_id, rollout_data_curr_ref)
            if actor_trains:
                ray.get(actor_model.async_train(rollout_id, rollout_data_curr_ref, external_data=value_refs))
            else:
                ray.get(value_refs)
        else:
            ray.get(actor_model.async_train(rollout_id, rollout_data_curr_ref))

        if save_checkpoint:
            with measure_phase("checkpoint", rollout_id):
                force_sync = release_train or save_dataset or rollout_id == args.num_rollout - 1
                if actor_trains:
                    actor_model.save_model(rollout_id, force_sync=force_sync)
                if args.use_critic:
                    critic_model.save_model(rollout_id, force_sync=force_sync)
                if args.rollout_global_dataset:
                    ray.get(rollout_manager.save.remote(rollout_id))

        # Evaluate the just-trained actor using the normal prefetch and publication barrier.
        evaluate = should_run_periodic_action(rollout_id, args.eval_interval, num_rollout_per_epoch)
        if release_train or (rollout_id + 1) % args.update_weights_interval == 0 or (evaluate and actor_trains):
            # sync generate before update weights to prevent update weight in the middle of generation
            if pending is not None:
                with measure_phase("prefetch_wait", rollout_id):
                    prepared = ray.get(pending)
                pending = None
            with measure_phase("weight_publish", rollout_id):
                actor_model.update_weights()

        if evaluate:
            ray.get(rollout_manager.eval.remote(rollout_id))


if __name__ == "__main__":
    args = parse_args()
    train(args)
