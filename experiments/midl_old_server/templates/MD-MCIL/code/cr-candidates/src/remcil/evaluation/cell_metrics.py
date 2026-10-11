"""Additional source-cell forgetting; never replace original F/BWT silently."""
import json
from pathlib import Path
from remcil.compensation.visibility import first_open


def cell_metrics(spec,stage,per_stage):
    t=spec.stage_index(stage);tau=first_open(spec);details=[];diseases={}
    for (c,g),birth in tau.items():
        if birth>=t:continue
        values=[per_stage.get(k,{}).get((c,g),{}).get('AP') for k in range(birth,t+1)]
        defined=all(v is not None for v in values)
        f=max(values[:-1])-values[-1] if defined else None
        b=values[-1]-values[0] if defined else None
        row={'class_id':c,'class_name':spec.global_classes[c],'source':g,'tau':birth,'stage':stage,
             'F_cell':f,'BWT_cell':b,'defined':defined,'reason':None if defined else 'missing_or_undefined_AP'}
        details.append(row);diseases.setdefault(c,[]).append(row)
    complete=all(r['defined'] for r in details)
    def average(metric):
        if not details or not complete:return None
        return sum(sum(r[metric] for r in rows)/len(rows) for rows in diseases.values())/len(diseases)
    return {'stage':stage,'F_cell':average('F_cell'),'BWT_cell':average('BWT_cell'),
            'eligible_diseases':len(diseases),'eligible_cells':len(details),'defined':bool(details) and complete,
            'definition':'tau<current; signed past best excluding current; equal eligible sources within disease then equal diseases',
            'cells':details}


def save_cell_metrics(root,spec,stage,split):
    from remcil.training.runner import _write_json
    histories={}
    for t,s in enumerate(spec.stage_names[:spec.stage_index(stage)+1]):
        path=Path(root)/'metrics'/f'{split}_{s}_per_class.json'
        if path.exists():histories[t]={(r['class_id'],r['source']):r for r in json.loads(path.read_text())}
    result=cell_metrics(spec,stage,histories)
    _write_json(Path(root)/'metrics'/f'{split}_{stage}_cell.json',result)
    return result
