import numpy as np
def forward(model,x,torch):
 with torch.inference_mode():
  logits=model(((torch.from_numpy(np.array(x)).unsqueeze(1).float()/255.-.5)/.25).to('cuda:0'))
  if not torch.isfinite(logits).all():raise ValueError('nonfinite logits')
  p=logits.sigmoid().cpu().numpy()
  if not np.isfinite(p).all() or ((p<0)|(p>1)).any():raise ValueError('invalid probabilities')
 return p
