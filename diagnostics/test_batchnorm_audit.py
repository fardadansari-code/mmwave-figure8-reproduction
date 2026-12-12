"""Small artificial mathematical fixtures, never DeepMIMO experimental results."""
import ast
import copy
import hashlib
import importlib.util
import json
import math
import tempfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT=Path(__file__).resolve().parents[1]
torch.set_num_threads(2)


def approved_model_namespace():
    notebook=json.loads((ROOT/'reproduce_figure8.ipynb').read_text(encoding='utf-8'))
    selected=['s5-config','s5-cnn','s5-transformer','s5-jct','s5-models','s6-core']
    namespace={'torch':torch,'nn':nn,'np':np,'math':math,'copy':copy,
               'S5_FACTORY_KWARGS':{'device':'cpu','dtype':torch.float32}}
    for cid in selected:
        cell=next(c for c in notebook['cells'] if c.get('id')==cid)
        tree=ast.parse(''.join(cell['source']))
        wrapper=tree.body[0]
        # Reuse only the approved definitions: do not execute any notebook cell.
        nodes=[n for n in wrapper.body[0].body if isinstance(n,(ast.ClassDef,ast.FunctionDef))]
        exec(compile(ast.Module(body=nodes,type_ignores=[]),cid,'exec'),namespace)
    return namespace


def main():
    namespace=approved_model_namespace()
    config=json.loads((ROOT/'architecture_config.json').read_text())
    namespace['validate_architecture_config'](config)
    namespace['S5CFG']=config
    spec=importlib.util.spec_from_file_location('bn_audit',ROOT/'diagnostics/batchnorm_audit.py')
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    torch.manual_seed(2026)
    # Deliberately artificial fixture; twelve short vectors exercise moments only.
    x=torch.linspace(0,1,12*16,dtype=torch.float32).reshape(12,1,16)
    y=torch.arange(12,dtype=torch.int64)
    models=namespace['build_figure8_models'](config,seed=2026,device='cpu')
    checked=[]
    for name,model in models.items():
        model.eval();before={k:v.clone() for k,v in model.state_dict().items()}
        with torch.inference_mode():
            output=model(x)
            values=model.stem_conv(x).to(torch.float64)
        assert output.shape==(12,64) and torch.isfinite(output).all()
        clone=copy.deepcopy(model)
        weights_before=helper._parameter_hash(model)
        loader=DataLoader(TensorDataset(x,y),batch_size=5,shuffle=False)
        report=helper.calibrate_training_bn(clone,loader,torch,torch.device('cpu'))
        expected_mean=values.mean(dim=(0,2))
        flat=values.transpose(0,1).reshape(8,-1)
        expected_var=flat.var(dim=1,unbiased=True)
        torch.testing.assert_close(clone.stem_bn.running_mean,expected_mean.to(torch.float32),rtol=1e-6,atol=1e-7)
        torch.testing.assert_close(clone.stem_bn.running_var,expected_var.to(torch.float32),rtol=1e-6,atol=1e-7)
        assert report['training_activation_values_per_channel']==12*16
        assert report['labels_used'] is False and report['validation_or_test_used'] is False
        assert helper._parameter_hash(model)==weights_before==helper._parameter_hash(clone)
        for key,value in before.items():torch.testing.assert_close(model.state_dict()[key],value,rtol=0,atol=0)
        # Changing only labels cannot change calibration moments.
        other=copy.deepcopy(model)
        altered=DataLoader(TensorDataset(x,(y+17)%64),batch_size=4,shuffle=False)
        helper.calibrate_training_bn(other,altered,torch,torch.device('cpu'))
        torch.testing.assert_close(other.stem_bn.running_mean,clone.stem_bn.running_mean,rtol=1e-6,atol=1e-7)
        torch.testing.assert_close(other.stem_bn.running_var,clone.stem_bn.running_var,rtol=1e-6,atol=1e-7)
        # No validation vectors are supplied to the calibrator at all.
        evaluated, gates=helper._evaluate_with_gate(model,loader,namespace['t6_evaluate'],nn.CrossEntropyLoss(reduction='sum'),torch,torch.device('cpu'))
        assert evaluated['samples']==12 and math.isfinite(evaluated['loss'])
        if name=='jct':
            assert gates['samples']==12 and abs(gates['cnn_mean']+gates['transformer_mean']-1)<1e-6
            assert len(model.core.gate._forward_hooks)==0
        else:assert gates is None
        checked.append({'model':name,'forward_shape':[12,64],'moment_aggregation':'PASS',
                        'parameter_and_original_state_preservation':'PASS','label_independence':'PASS'})
    baseline=json.loads((ROOT/'provenance/v1_baseline.json').read_text())
    checkpoint_base=ROOT/'drive_artifacts/models/stage6/figure8_v1'/baseline['protocol_id']/'full/c919a9cd261f'
    state_audit=[]
    expected_updates=math.ceil(341794/32)*30
    for name in ['cnn','transformer','jct']:
        for seed in range(42,47):
            p=checkpoint_base/name/f'seed_{seed}'/'last.pt'
            digest_before=hashlib.sha256(p.read_bytes()).hexdigest()
            saved=torch.load(p,map_location='cpu',weights_only=True)
            family=namespace['build_figure8_models'](config,seed=seed,device='cpu')
            model=family.pop(name);model.load_state_dict(saved['model_state'],strict=True);model.eval()
            for tensor in model.state_dict().values():
                if tensor.is_floating_point():assert torch.isfinite(tensor).all()
            assert int(model.stem_bn.num_batches_tracked)==expected_updates
            assert bool((model.stem_bn.running_var>=0).all())
            with torch.inference_mode():assert model(x[:3]).shape==(3,64)
            assert hashlib.sha256(p.read_bytes()).hexdigest()==digest_before
            state_audit.append({'model':name,'seed':seed,'bn_training_updates':int(model.stem_bn.num_batches_tracked),
                                'expected_training_updates':expected_updates,
                                'minimum_bn_variance':float(model.stem_bn.running_var.min()),
                                'maximum_bn_variance':float(model.stem_bn.running_var.max()),
                                'checkpoint_load_and_finite_forward':'PASS','source_bytes_unchanged':True})
    result={'record_type':'LOCAL_MATHEMATICAL_FIXTURES_AND_FROZEN_CHECKPOINT_INSPECTION',
            'status':'PASS','torch':str(torch.__version__),'numpy':np.__version__,'device':'cpu',
            'fixture_scope':'Artificial twelve-vector fixtures only; no synthetic DeepMIMO substitution or accuracy result',
            'fixture_checks':checked,'actual_checkpoint_checks':state_audit,
            'not_executed':['Actual dataset validation and train-only BN recalibration','Optimizer steps','New training','Test-set evaluation']}
    output=ROOT/'diagnostics/reports';output.mkdir(parents=True,exist_ok=True)
    (output/'v2_bn_helper_local_checks.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'status':result['status'],'fixture_models':len(checked),
                      'actual_checkpoints_loaded':len(state_audit),'expected_training_bn_updates':expected_updates,
                      'actual_dataset_validation':'PENDING_COLAB'},indent=2))


if __name__=='__main__':main()
