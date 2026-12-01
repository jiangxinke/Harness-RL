"""GraphPO-inspired virtual equivalence over evidence-grounded path summaries.

GraphPO §4.2: summarize accumulated path state, embed it, threshold cosine for
non-causal pairs, and union virtual classes without replacing direct contexts.
DCC uses its already grounded team-state replay as a deterministic extractor;
this is not the paper's policy-LLM summarizer or SFR embedding model.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
import re

from .dcc_graph import _canonical
from .dcc_semantic import _phrase

RULE = 'graphpo-current-information-v3'


def _clean(value):
    # Internal proof/check IDs and row positions are provenance, not meaning.
    if isinstance(value, (list, tuple)):
        return ' / '.join(_clean(v) for v in value)
    if isinstance(value, str):
        value = re.sub(r'\b[0-9a-f]{32,64}\b', '', value)
        if re.fullmatch(r'[-+]?\d+(?:\.\d+)?[eE][-+]?\d+',value):
            from decimal import Decimal
            return format(Decimal(value),'f')
    return _phrase(value)


def semantic_sections(state):
    sections = defaultdict(set)
    for kind, subject, value in state.facts:
        sections[kind].add(f'{_clean(subject)}: {_clean(value)}')
    for kind, subject, value in state.verification:
        sections['verification'].add(f'{_clean(subject)}: {_clean(value)}')
    return dict(sections)


def summarize(state):
    sections = semantic_sections(state)
    # Joint encoding of the complete structured summary, not a bag of averaged
    # independent fact vectors. Duplicate support/wording does not add weight.
    rows = [f'Team task state: {state.phase}.']
    for section, entries in sorted(sections.items()):
        rows.append(f'{section.replace("_", " ")}:')
        rows.extend(f'- {text}' for text in sorted(entries))
    if not sections:
        rows.append('No material-grounded task progress has been established.')
    return '\n'.join(rows)


def _quantity_values(value):
    return tuple(re.findall(r'(?<![\w])[-+]?(?:[$€£]\s*)?\d+(?:[.,]\d+)*(?:e[-+]?\d+)?(?:%|\s*(?:usd|eur|gbp|cny))?',str(value),re.I))


def _assertion_anchors(text):
    """Stable operands, not a sentence's wording or an opaque check ID."""
    from decimal import Decimal
    quantities=[]
    for raw in _quantity_values(text):
        match=re.search(r'[-+]?\d+(?:[.,]\d+)*(?:e[-+]?\d+)?',raw,re.I)
        if match:
            number=Decimal(match[0].replace(',',''))
            if '%' in raw:number/=100
            quantities.append(str(number.normalize()))
    entities=re.findall(r'\b(?:team|player)\s+[a-z]\b',text.lower())
    ordinals=re.findall(r'\b(?:first|second|third)\b',text.lower())
    units=re.findall(r'\b(?:usd|eur|gbp|cny)\b',text.lower())
    for symbol,currency in [('$','usd'),('€','eur'),('£','gbp')]:
        units.extend([currency]*text.count(symbol))
    return sorted(quantities),sorted(entities),sorted(ordinals),sorted(units)


def conflicts(left, right):
    """DCC boundary/explicit contradictions only; absence is not disagreement.

    In particular this does NOT require equal fact sets, check hashes, labels,
    proof paths, verification wording or number of records before similarity.
    """
    reasons=[]
    if left.phase!=right.phase:
        reasons.append('delivery_phase_conflict')
    # Verified/not-verified is a material distinction; synonyms of a check's
    # subject may still be matched by the semantic summary.
    if bool(left.verification)!=bool(right.verification):
        reasons.append('verification_presence_conflict')
    lv={_canonical(s):v for _,s,v in left.verification}
    rv={_canonical(s):v for _,s,v in right.verification}
    if any(lv[k]!=rv[k] for k in lv.keys()&rv.keys()):
        reasons.append('explicit_verdict_conflict')
    def named_values(state):
        result=defaultdict(set)
        for kind,subject,value in state.facts:
            if kind in ('conclusion','claim'):
                result[(kind,_canonical(subject))].add(_canonical(value))
        return result
    lhs,rhs=named_values(left),named_values(right)
    for key in lhs.keys()|rhs.keys():
        if key[0]=='claim' and lhs.get(key)!=rhs.get(key):
            reasons.append('explicit_claim_conflict')
            continue
    for key in lhs.keys()&rhs.keys():
        if key[0]=='claim':
            continue
        if lhs[key]==rhs[key]:
            continue
        a,b=[{(tuple(_assertion_anchors(v)[0]),tuple(_assertion_anchors(v)[3])) for v in values}
             for values in (lhs[key],rhs[key])]
        if a!=b and any(numbers or units for numbers,units in a|b):
            reasons.append('explicit_quantity_conflict')
        # Do not silently turn contradictory assertions into paraphrases.
        values=lhs[key]|rhs[key]
        if any(re.search(r'\b(?:not|no|never|unavailable|available|false|true|violated|satisfied)\b',v,re.I) for v in values):
            reasons.append('explicit_polarity_conflict')
    def relations(state):
        result=defaultdict(set)
        for kind,subject,value in state.facts:
            if subject=='directed relation' and len(value)>=3:
                result[(value[0],tuple(sorted(value[1:3])))].add(_canonical(value))
        return result
    lhs,rhs=relations(left),relations(right)
    if any(lhs[k]!=rhs[k] for k in lhs.keys()&rhs.keys()):
        reasons.append('explicit_direction_conflict')
    return sorted(set(reasons))


def causal_pairs(members, observations, actions):
    """Block ancestor/descendant equivalences using real occurrence provenance.

    Same branch positions are ordered. Cross-branch vector clocks reflect only
    recorded delegation/receipt ancestry; unrelated sibling log order is ignored.
    Return provenance, not an invented log-wide total order.
    """
    result={}
    for i,a in enumerate(members):
        for b in members[i+1:]:
            found=None
            for oi in observations.get(a,()):
                for oj in observations.get(b,()):
                    if oi['episode_id']!=oj['episode_id']:
                        continue
                    if oi['rollout']==oj['rollout']:
                        found=dict(reason='same_branch_ancestor',observations=[oi['occurrence'],oj['occurrence']])
                        break
                    x,y=oi.get('boundary') or {},oj.get('boundary') or {}
                    if x.get('event') is not None and y.get('event') is not None and (
                        y.get('causal_clock',{}).get(oi['branch'],-1)>=x['event'] or
                        x.get('causal_clock',{}).get(oj['branch'],-1)>=y['event']):
                        found=dict(reason='delegation_receipt_ancestor',observations=[oi['occurrence'],oj['occurrence']])
                        break
                if found:break
            if found:result[a,b]=found
    return result


def partition(size, states, threshold, model, cache, questions, observations=None):
    from .dcc_semantic import get_encoder
    if not model or not model.startswith('local-minilm-summary-v2:'):
        raise ValueError('GraphPO-inspired embedding requires a pinned local-minilm-summary-v2 model')
    encoder=get_encoder(model)
    ids=sorted(states)
    summaries={i:summarize(states[i]) for i in ids}
    values=encoder.encode_summaries([summaries[i] for i in ids])
    vectors=dict(zip(ids,values,strict=True))
    sections={i:semantic_sections(states[i]) for i in ids}
    sentences=sorted({text for parts in sections.values() for entries in parts.values() for text in entries})
    sentence_vectors=dict(zip(sentences,encoder.encode_summaries(sentences),strict=True))

    def semantic_coverage(a,b):
        alignments=[]
        # The DCC equivalence target is (phase, facts, verification), not merely
        # document/topic similarity. Compare every semantic assertion in both
        # directions within its progress stage. This permits paraphrases and
        # many-to-one duplicates, while unmatched new knowledge/delivery cannot
        # be drowned out by a long common evidence section.
        for section in sorted(sections[a].keys() | sections[b].keys()):
            left,right=sections[a].get(section,set()),sections[b].get(section,set())
            if not left or not right:
                alignments.append(dict(section=section,score=0.,reason='unmatched_progress_stage'))
                continue
            for source,target,direction in ((left,right,'forward'),(right,left,'reverse')):
                for text in sorted(source):
                    choices=[(sum(v*w for v,w in zip(sentence_vectors[text],sentence_vectors[other],strict=True))
                              if _assertion_anchors(text)==_assertion_anchors(other) else -1.,other)
                             for other in target]
                    score,matched=max(choices)
                    alignments.append(dict(section=section,direction=direction,text=text,matched=matched,score=score))
        return min((r['score'] for r in alignments),default=1.),alignments
    causal=causal_pairs(ids,observations or {},())
    records={}
    proposals=[]
    for slot,a in enumerate(ids):
        for b in ids[slot+1:]:
            left,right=states[a],states[b]
            if left.context!=right.context:continue
            reasons=conflicts(left,right)
            if (a,b) in causal:reasons.append(causal[a,b]['reason'])
            coverage,alignments=semantic_coverage(a,b)
            if coverage<threshold:reasons.append('unmatched_semantic_progress')
            similarity=max(-1.,min(1.,sum(v*w for v,w in zip(vectors[a],vectors[b],strict=True))))
            key=hashlib.sha256(_canonical([RULE,model,threshold,left.context,summaries[a],summaries[b],reasons]).encode()).hexdigest()
            row=dict(nodes=[a,b],rule=RULE,method='embedding',model=model,similarity=similarity,
                compatible=not reasons,threshold_pass=similarity>=threshold,accepted=False,
                semantic_coverage=coverage,alignments=alignments,
                reasons=reasons,summary_digests=[hashlib.sha256(summaries[i].encode()).hexdigest() for i in (a,b)])
            if (a,b) in causal:row['causal_witness']=causal[a,b]
            records[key]=row
            if not reasons and similarity>=threshold:
                proposals.append((-similarity,a,b,key))
    # Union-Find, as in GraphPO, with a class-level non-causal/contradiction check
    # so a transitive bridge cannot reintroduce a forbidden pair. We intentionally
    # do not demand all cross-member cosine scores pass (not complete-link).
    parent=list(range(size));members={i:{i} for i in range(size)}
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    for _,a,b,key in sorted(proposals):
        x,y=find(a),find(b)
        if x==y:
            records[key]['accepted']=True
            records[key]['union']='already_same_class'
            continue
        witness=None
        for i in sorted(members[x]):
            for j in sorted(members[y]):
                if tuple(sorted((i,j))) in causal or conflicts(states[i],states[j]):
                    witness=[i,j];break
            if witness:break
        if witness:
            records[key]['reasons'].append('class_level_causal_or_conflict')
            records[key]['class_witness']=witness
            continue
        if y<x:x,y=y,x
        parent[y]=x;members[x]|=members.pop(y)
        records[key]['accepted']=True
        records[key]['union']='joined'
    classes=sorted([sorted(v) for v in members.values()],key=min)
    metadata=dict(rule=RULE,threshold=threshold,clustering='union-find with class-level noncausal/contradiction veto',
        reference='https://arxiv.org/html/2606.18954v1#S4.SS2',
        deviations=['deterministic grounded S_team summary, not policy-LLM generated summary',
                    'local MiniLM, not SFR-Embedding-2-R',
                    'existing exact partitions retained; new unions noncausal, existing self loops are unchanged',
                    'DCC delivery and explicit contradiction checks; no exact fact/check-set equality'],
        coverage_rule='bidirectional semantic assertion coverage within progress stages, same cosine threshold; permits paraphrases and duplicate assertions',
        states=[dict(exact_node=i,summary=summaries[i],vector=vectors[i]) for i in ids])
    return classes,records,metadata
