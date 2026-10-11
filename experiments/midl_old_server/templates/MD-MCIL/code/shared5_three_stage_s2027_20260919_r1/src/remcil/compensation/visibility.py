"""Source supervision first-open times, derived only from ProtocolSpec."""
def first_open(spec):
    tau = {}
    for t,stage in enumerate(spec.stage_names):
        for source in spec.source_names:
            for c in spec.supervised_class_indices(stage,source):
                tau.setdefault((c,source),t)
    return tau


def visible_indices(spec, stage, source, *, before=False):
    t = spec.stage_index(stage)
    return tuple(c for (c,g),birth in first_open(spec).items() if g==source and (birth<t if before else birth<=t))
