from common import *
import zipfile,csv,io,collections,numpy as np,torch
from PIL import Image
from remcil.data.manifest_dataset import decode_radiograph_uint8,Radiograph2DLoader
root=P/'data/CheXpert/raw/chexpertchestxrays-u20210408';archive=root/'CheXpert-v1.0 batch 1 (validate & csv).zip';classes=['Lung Opacity','Cardiomegaly','Atelectasis','Pleural Effusion','Consolidation'];rows=list(csv.DictReader(open(R/'private/valid.csv')));private=[];counts=collections.Counter();studies={};samples=[]
with zipfile.ZipFile(archive) as z:
 names=z.namelist();normal={}
 for n in names:
  if '/valid/' in n:normal.setdefault('valid/'+n.split('/valid/',1)[1],[]).append(n)
 for i,row in enumerate(rows):
  parts=row['Path'].split('/');key='/'.join(parts[1:]);matches=normal.get(key,[]);counts['matches_'+str(len(matches))]+=1;patient=parts[2];study='/'.join(parts[2:4]);view=row['AP/PA'];frontal=row['Frontal/Lateral']=='Frontal' and view in ['AP','PA'];targets=[int(float(row[c])) if row[c].strip() in ['0','1','0.0','1.0'] else 0 for c in classes];mask=[row[c].strip() in ['0','1','0.0','1.0'] for c in classes];counts['frontal_eligible' if frontal else 'excluded_nonfrontal_or_unknown']+=1
  item={'row':i+2,'patient':patient,'study':study,'path':row['Path'],'zip_members':matches,'view':view,'frontal':frontal,'targets':targets,'mask':mask};private.append(item);studies.setdefault(study,[]).append(item)
  if frontal and len(matches)==1 and len(samples)<3:
   blob=z.read(matches[0]);original=decode_radiograph_uint8(io.BytesIO(blob));im=Image.open(io.BytesIO(blob)).convert('L');scale=224/max(im.size);wh=(max(1,round(im.width*scale)),max(1,round(im.height*scale)));canvas=Image.new('L',(224,224),0);canvas.paste(im.resize(wh,Image.BILINEAR),((224-wh[0])//2,(224-wh[1])//2));adapt=np.array(canvas);assert np.array_equal(original,adapt);input0=Radiograph2DLoader()._normalise(original);input1=(torch.from_numpy(adapt).unsqueeze(0).float()/255.-.5)/.25;assert torch.equal(input0,input1);samples.append({'anonymous_index':len(samples),'image_sha256':hashlib.sha256(blob).hexdigest(),'original_size':list(im.size),'resized_size':list(wh),'output_shape':list(input0.shape),'max_abs':0,'relative_L2':0,'finite':bool(torch.isfinite(input0).all())})
conflicts=[]
for study,items in studies.items():
 for c in range(5):
  observed={x['targets'][c] for x in items if x['mask'][c]}
  if len(observed)>1:conflicts.append({'study':study,'class':classes[c]})
write(R/'private/B_validation_records.json',private);write(R/'private/B_label_conflicts.json',conflicts)
# ZIP names only: no train image read, decompression or replication.
archives=[]
for f in sorted(root.glob('*.zip')):
 with zipfile.ZipFile(f) as z:
  nn=z.namelist();test=[n for n in nn if '/test/' in n.lower() or n.lower().endswith('groundtruth.csv')];archives.append({'archive':f.name,'bytes':f.stat().st_size,'entries':len(nn),'test_entries':len(test)})
write(R/'outputs/B_asset_audit.json',{'status':'VALIDATION_AVAILABLE_TEST_IMAGES_MISSING','validation':{'label_csv_sha256':sha(R/'private/valid.csv'),'rows':len(rows),'patients':len({x['patient'] for x in private}),'studies':len(studies),'retained_frontal_images':sum(x['frontal'] and len(x['zip_members'])==1 for x in private),'retained_frontal_studies':len({x['study'] for x in private if x['frontal'] and len(x['zip_members'])==1}),'retained_patients':len({x['patient'] for x in private if x['frontal'] and len(x['zip_members'])==1}),'matching_counts':dict(counts),'label_conflicts':len(conflicts),'label_columns':classes},'archives':archives,'test':{'image_status':'NOT_FOUND_IN_LOCATED_ASSETS','local_gold_csv':'NOT_FOUND','cross_subset_overlap':'NOT_ASSESSABLE_WITHOUT_TEST_METADATA'},'searched':['project data config and source_data','@WORKSPACE@ limited depth3 CheXpert names','CIL/raw/chexpert','CIL/audit/chexpert','all four located ZIP central directories only'],'official_sources':['https://stanfordmlgroup.github.io/competitions/chexpert/','https://github.com/rajpurkarlab/cheXpert-test-set-labels'],'RAD':'OUT_OF_SCOPE_NOT_REQUESTED','full_archive_extracted':False,'aggregation':'per-study max probability over explicitly frontal AP/PA','threshold':'same model and seed internal first-legal dev frontal study max','comparison_selection':'frozen 30 systems; no candidate C models'})
write(R/'evidence/B_preprocessing_acceptance.json',{'status':'PASS','samples':samples,'original_function':'decode_radiograph_uint8 + Radiograph2DLoader._normalise','processing':'PIL L; bilinear aspect-preserving resize; zero centered pad224; uint8/255; mean0.5 std0.25; one channel','tolerance':{'rtol':1e-5,'atol':1e-7},'evaluation_plan_sha256':sha(R/'evaluation_plan.json')});print('validation',len(rows),'frontal',sum(x['frontal'] for x in private),'studies',len(studies),'conflicts',len(conflicts))
