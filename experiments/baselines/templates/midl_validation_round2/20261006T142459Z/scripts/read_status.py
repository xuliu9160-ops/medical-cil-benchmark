from common import *
for file in ['status.json','queue/identity.json','outputs/T_completion.json','outputs/A2_completion.json','outputs/B2_completion.json','outputs/S_completion.json','completion.json']:
 p=R/file
 print(file, json.dumps(read(p),ensure_ascii=False,indent=2) if p.exists() else 'NOT_YET_DUE')
