"""Export all three GPU models alongside an independent CPU replay without pooling devices."""
from policy_summary import D,read,require,summary,digest,world

def export():
    source=D/'policy_results.json'
    data=read(source)
    previous=data['models'].pop('sd')
    require(previous['device']=='cpu','wrong companion')
    validation=next(D.glob('sd_confirmation_*/validation.json'))
    received=read(validation)
    score=validation.parent/'sd.json'
    require(received['accepted'] and received['source']==digest(score) and not received['failed'],'repeat requirement')
    gpu=summary(score)
    require(gpu['max_repeat_plan_m']<=.05 and gpu['max_repeat_score']<=.005 and gpu['device']=='cuda','thresholds')
    data['models'].update(sd=gpu,sd_cpu=previous)
    data['independent_check']=dict(script=digest(__file__),source_cpu_companion=digest(source),validation=digest(validation),
        gpu_runs=dict(first_calls=123,first_stop='raw061 repeated a17 local score drift > 0.005',second_calls=187,
                      second=received),sd_cpu_calls=187)
    result=D/'policy_devices.json'
    if result.exists():require(data==read(result),'changed')
    else:world.write(result,data)
    print(digest(result))
if __name__=='__main__': export()
