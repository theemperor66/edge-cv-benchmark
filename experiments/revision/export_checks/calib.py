
import json,random,os,zipfile,urllib.request,concurrent.futures as cf
z=zipfile.ZipFile("/path/to/bsc-cv//datasets/coco_val/annotations_trainval2017.zip")
files=[i["file_name"] for i in json.load(z.open("annotations/instances_train2017.json"))["images"]]
random.seed(42); calib=random.sample(files,300); os.makedirs("/path/to/bsc-cv//export_yolo12/calib/images",exist_ok=True)
def f(n):
    p="/path/to/bsc-cv//export_yolo12/calib/images/"+n
    if os.path.exists(p) and os.path.getsize(p)>0: return 1
    for _ in range(3):
        try: urllib.request.urlretrieve("http://images.cocodataset.org/train2017/"+n,p); return 1
        except Exception as e: err=e
    print("failed",n,err); return 0
with cf.ThreadPoolExecutor(16) as ex: ok=sum(ex.map(f,calib))
json.dump(calib,open("/path/to/bsc-cv//export_yolo12/calib_list.json","w")); print("train list",len(files),"| downloaded",ok,"/ 300 | first",calib[:3]); print("CALIB_DONE")
