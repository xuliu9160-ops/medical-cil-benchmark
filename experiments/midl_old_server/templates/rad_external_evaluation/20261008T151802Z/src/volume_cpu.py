from common import *
import io, zipfile, dataclasses, time, gc, math
import numpy as np

def convert(c,views=False):
 from remcil.data.volume_preprocess import Canonical,InputConfig,prepare,check_orientation
 from remcil.data.volume_qc import air_peak
 t=time.monotonic();p=RAW/c['file'];before=stat(p)
 assert before==c['raw_stat'],'raw identity drift before read'
 payload=p.read_bytes();assert len(payload)==c['official_size'],'size mismatch'
 md5=hashlib.md5(payload).hexdigest();h=hashlib.sha256(payload).hexdigest()
 write('private/integrity/'+c['file']+'.json',{'file':c['file'],'raw_sha256':h,'actual_md5':md5,'official_checksum':c['official_checksum'],'bytes':len(payload),'stat':before,'official_match':'md5:'+md5==c['official_checksum']})
 assert 'md5:'+md5==c['official_checksum'],'official MD5 mismatch'
 with zipfile.ZipFile(io.BytesIO(payload)) as z:
  members=z.infolist();assert [m.filename for m in members]==['ct.npy'],'unexpected ZIP schema'
  member=members[0];assert not (member.flag_bits&1),'encrypted member'
  # read_array consumes the complete member; ZipExtFile checks CRC on EOF.
  with z.open(member) as f:
   a=np.lib.format.read_array(f,allow_pickle=False);assert f.read()==b'','trailing NPY bytes'
  crc={'member':'ct.npy','crc32':f'{member.CRC:08x}','uncompressed_bytes':member.file_size,'status':'PASS'}
 del payload
 assert stat(p)==before,'raw identity drift during read'
 assert a.dtype==np.dtype('int16') and a.ndim==3,'dtype/dim gate'
 m=c['metadata'];e=c['extrema'];shape=[int(float(m['final_numslices'])),int(float(m['final_square'])),int(float(m['final_square']))]
 assert list(a.shape)==shape==[int(float(e['shape'+str(i)])) for i in range(3)],'release geometry mismatch'
 assert m['orig_orientation']=='1,0,0,0,1,0','unsupported original IOP'
 spacing=float(m['final_spacing']);assert spacing==0.8,'unexpected final spacing'
 assert np.isfinite(a).all(),'nonfinite';lo=int(a.min());hi=int(a.max());assert -1000<=lo<=hi<=1000,'HU release range gate'
 fingerprint=hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode());fingerprint.update(memoryview(np.ascontiguousarray(a)).cast('B'))
 bounds=[(e['sup_axis0min'],e['inf_axis0max']),(e['ant_axis1min'],e['pos_axis1max']),(e['rig_axis2min'],e['lef_axis2max'])]
 extrema_valid=all(0<=float(x)<=float(y)<=a.shape[i] for i,(x,y) in enumerate(bounds))
 # Fixed source convention; no invented affine, no second rescale or spacing interpolation.
 canonical=Canonical(array=a[::-1,::-1,::-1],spacing=(spacing,)*3,original_orientation='IPL_release_convention')
 orientation=check_orientation(canonical.array);peak=air_peak(canonical.array,slice_axis=0)
 assert orientation.verdict!='undefined' and peak.verdict!='undefined','undefined QC instrument'
 output,rec=prepare(canonical,InputConfig(name='body_iso',crop_to_body=True))
 assert rec['body_box']['fill']>0,'empty body'
 out=R/'private/cache'/c['file'].replace('.npz','.npy');tmp=out.with_suffix('.npy.tmp')
 with tmp.open('wb') as f:np.save(f,output,allow_pickle=False)
 os.replace(tmp,out)
 if views:
  import matplotlib;matplotlib.use('Agg')
  import matplotlib.pyplot as plt
  fig,ax=plt.subplots(2,3,figsize=(11,7))
  for axis in range(3):
   sl=[slice(None)]*3;sl[axis]=a.shape[axis]//2
   ax[0,axis].imshow(canonical.array[tuple(sl)],cmap='gray',vmin=-1000,vmax=1000,origin='lower');ax[0,axis].set_title(['Axial A/R','Coronal S/R','Sagittal S/A'][axis])
   # Body box lines projected into the displayed plane, independent of labels.
   others=[i for i in range(3) if i!=axis];bb=rec['body_box']['box']
   for x in bb[others[1]]:ax[0,axis].axvline(x,color='red',linewidth=.6)
   for y in bb[others[0]]:ax[0,axis].axhline(y,color='red',linewidth=.6)
   sl[axis]=56;ax[1,axis].imshow(output[tuple(sl)],cmap='gray',vmin=-1000,vmax=1000,origin='lower')
  fig.tight_layout();fig.savefig(R/'private/technical'/c['file'].replace('.npz','.png'),dpi=100);plt.close(fig)
 result={'scan_id':c['scan_id'],'file':c['file'],'status':'PASS','utc':utc(),'raw_stat':before,'raw_sha256':h,'official_md5':c['official_checksum'],'actual_md5':md5,'CRC':crc,'key':'ct','dtype':str(a.dtype),'shape':list(a.shape),'range':[lo,hi],'finite':True,'content_sha256':fingerprint.hexdigest(),'extrema_bounds_valid':extrema_valid,'orientation':{**dataclasses.asdict(orientation),'verdict':orientation.verdict},'air_peak':{**dataclasses.asdict(peak),'verdict':peak.verdict},'preprocessing':rec,'cache_path':str(out.relative_to(R)),'cache_sha256':sha(out),'runtime':'float32[None] no scaling','seconds':time.monotonic()-t,'identity':sha(R/'preprocessing.frozen.json')}
 write('private/qc/'+c['file']+'.json',result)
 return result

if __name__=='__main__':
 cpu();c=next(c for c in read(R/'private/cohort.before_decode.json') if c['file']==sys.argv[1]);convert(c,views='--views' in sys.argv)
