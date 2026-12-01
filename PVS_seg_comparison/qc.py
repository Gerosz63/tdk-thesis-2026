from pathlib import Path
import SimpleITK as sitk

def check_orientation(input_path):
     img = sitk.ReadImage(str(input_path))
     o = sitk.DICOMOrientImageFilter_GetOrientationFromDirectionCosines(img.GetDirection())
     return o == "LPS", o

def main():
     root = Path(__file__).parent.resolve()
     parc_p = root / "brain_parcellations"
     PVS_mask_p = root / "ePVS_masks"
     res_p = root / "Results"

     if parc_p.exists():
          print("[OK] Parcellation folder exists!")
     else:
          print("[ERR] Parcellation folder NOT exists!")
     if PVS_mask_p.exists():
               print("[OK] PVS mask folder exists!")
     else:
          print("[ERR] PVS mask folder NOT exists!")
     if res_p.exists():
               print("[OK] Results folder exists!")
     else:
          print("[ERR] Results folder NOT exists!")

     subj_library = {}
     for e in parc_p.glob("*.nii.gz"):
          otf, o = check_orientation(e)
          if not otf:
               print(f"[ERR] File {e.name} is not LPS oriented! ({o})")
          parts = e.name.split('_', 2)[:2]
          subjid = parts[0]
          tp = parts[1]
          if subjid not in subj_library.keys():
               subj_library[subjid] = {tp: {"BP": True}}
          else:
               subj_library[subjid][tp] = {"BP": True}
          
     for model in PVS_mask_p.iterdir():
          for e in model.glob("*.nii.gz"):
               otf, o = check_orientation(e)
               if not otf:
                    print(f"[ERR] File {e.name} is not LPS oriented! ({o})")
               parts = e.name.split('.', 1)[0].split('_')
               subjid = parts[0]
               tp = parts[1]
               model_name = model.name
               exp_type = "raw" if len(parts) == 2 else parts[2] 
               if subjid not in subj_library.keys():
                    subj_library[subjid] = {tp: {model_name: {exp_type: True}}}
               elif tp not in subj_library[subjid].keys():
                    subj_library[subjid][tp] = {model_name: {exp_type: True}}
               elif model_name not in subj_library[subjid][tp].keys():
                    subj_library[subjid][tp][model_name] = {exp_type: True}
               else:
                    subj_library[subjid][tp][model_name][exp_type] = True

     correct_from = {
          'tp1': {
               'BP': True,
               'Eric': {'raw': True, 'sks': True, 'LPS': True, 'LPSsks': True},
               'Valentin': {'raw': True, 'sks': True, 'LPS': True, 'LPSsks': True}
          },
          'tp2': {
               'BP': True,
               'Eric': {'raw': True, 'sks': True, 'LPS': True, 'LPSsks': True},
               'Valentin': {'raw': True, 'sks': True, 'LPS': True, 'LPSsks': True}
          }
     }
     for id, e in subj_library.items():
          print(f"[INFO] Processing id: {id}")
          for tp, rec in correct_from.items():
               if tp not in e.keys():
                    print(f"[ERR] Missing timepoint: {tp}")
               else:
                    for k, v in rec.items():
                         if k not in e[tp].keys():
                              print(f"[ERR] Missing key from timepoint {tp}: {k} ({', '.join(e[tp].keys())})")
                         elif type(v) != bool:
                              for kk in v.keys():
                                   if kk not in e[tp][k]:
                                        print(f"[ERR] Missing type {kk} from model {k} at timepoint: {tp}")

     
     #print(subj_library)
                
if __name__ == "__main__":
    main()