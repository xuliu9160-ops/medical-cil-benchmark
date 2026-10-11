"""Class-logit Integrated Gradients on the full 2D/3D input."""
import numpy as np,torch

def integrated_gradients(model,x,target,steps=32,quadrature="trapezoid"):
    """Full-input IG. Power substitution resolves the sharp zero-input endpoint.

    alpha=u**3 is a change of integration variable, not a different baseline
    or attribution definition. Nodes and weights are fixed before reading a case.
    """
    if steps < 1:
        raise ValueError("integration steps must be positive")
    if quadrature == "trapezoid":
        points=[(k/steps,(.5 if k in (0,steps) else 1.)/steps) for k in range(steps+1)]
    elif quadrature == "power_gauss_legendre":
        nodes,weights=np.polynomial.legendre.leggauss(steps)
        u=(nodes+1)/2
        points=zip(u**3,weights/2*3*u**2)
    else:
        raise ValueError(f"unknown quadrature: {quadrature}")
    model.eval();baseline=torch.zeros_like(x);total=torch.zeros_like(x,dtype=torch.float64)
    for alpha,weight in points:
        point=(baseline+(x-baseline)*float(alpha)).detach().requires_grad_(True)
        logit=model(point)[0,target]
        grad=torch.autograd.grad(logit,point)[0]
        total+=grad.detach().double()*float(weight)
    attribution=((x-baseline).double()*total).to(x.dtype)
    with torch.no_grad():score=float(model(x)[0,target]);reference=float(model(baseline)[0,target])
    mass=float(attribution.double().sum());return attribution.detach(),{'logit':score,'baseline_logit':reference,'attribution_sum':mass,'completeness_abs_error':abs(mass-(score-reference)), 'quadrature':quadrature, 'integration_steps':steps}

def patch_sums(attribution,patch):
    positive=attribution.clamp(min=0)
    fn=torch.nn.functional.avg_pool2d if positive.ndim==4 else torch.nn.functional.avg_pool3d
    return fn(positive,patch,stride=patch).flatten().cpu().numpy()*patch**(positive.ndim-2)

def occluded(model,x,target,indices,patch,shape):
    mask=torch.zeros_like(x,dtype=torch.bool)
    for flat in indices:
        coords=np.unravel_index(int(flat),shape);slices=tuple(slice(c*patch,(c+1)*patch) for c in coords);mask[(0,0,*slices)]=True
    with torch.no_grad():return float(model(x.masked_fill(mask,0))[0,target])

def sanity(model,x,target,attribution,config,logit):
    alternate=1 if target==0 else 0
    alt,_=integrated_gradients(model,x,alternate,config['integration_steps'],config.get('quadrature','trapezoid'))
    relative=float((attribution-alt).abs().sum()/(attribution.abs().sum()+alt.abs().sum()+1e-12))
    patch=config['occlusion_patch_size'];shape=tuple(s//patch for s in x.shape[2:]);scores=patch_sums(attribution,patch);n=max(1,int(np.ceil(len(scores)*config['occlusion_fraction_patches'])));top=np.argsort(-scores,kind='stable')[:n]
    top_drop=logit-occluded(model,x,target,top,patch,shape);rng=np.random.default_rng(config['random_seed']);random_drops=[logit-occluded(model,x,target,rng.choice(len(scores),n,replace=False),patch,shape) for _ in range(config['random_occlusion_repeats'])]
    return {'target_replacement_relative_l1':relative,'target_replacement_pass':relative>config['target_replacement_relative_l1_min'],'top_occlusion_logit_drop':top_drop,'random_occlusion_mean_logit_drop':float(np.mean(random_drops)),'random_occlusion_logit_drops':random_drops,'occluded_patches':n,'total_patches':len(scores),'full_model_input_shape':list(x.shape),'top_exceeds_random':top_drop>float(np.mean(random_drops))}

def display(array,modality,attribution=False):
    array=np.asarray(array)
    if modality=='native_2d':return array
    # Canonical model axes S,A,R; fixed radiological display flips only, never input flips.
    d,h,w=array.shape
    return np.concatenate([array[d//2,::-1,::-1],array[::-1,h//2,::-1],array[::-1,::-1,w//2]],axis=1)


def acceptance(details,config):
    """Numerical accuracy is required even when perturbation checks look favorable."""
    numerical=all(r['completeness_abs_error'] <= config['completeness_atol'] + config['completeness_rtol'] * abs(r['logit']-r['baseline_logit']) for r in details)
    contrast=all(r['target_replacement_pass'] for r in details)
    gap=float(np.mean([r['top_occlusion_logit_drop']-r['random_occlusion_mean_logit_drop'] for r in details]))
    return {'passed':bool(numerical and contrast and gap>0),'completeness_all_pass':numerical,'target_replacement_all_pass':contrast,'mean_top_minus_random_logit_drop':gap,'rule':config['sanity_rule'],'cases':details}
