import os, sys, json, time, collections
os.environ["TABLEFIND_OCR_CACHE"]=r"C:\coding\pdf_table_extractor\out\noise\ocrcache"
os.environ["TABLEFIND_OCR_THREADS"]="1"
sys.path.insert(0,r'C:\coding\pdf_table_extractor'); sys.path.insert(0,r'C:\coding\pdf_table_extractor\bench')
import degrade; degrade.install(sys.argv[1])
import pypdfium2 as pdfium
from tablefind import ocr
T=collections.Counter(); N=collections.Counter()
def wrap(name):
    f=getattr(ocr,name)
    def g(*a,**k):
        t=time.perf_counter(); r=f(*a,**k); T[name]+=time.perf_counter()-t; N[name]+=1; return r
    setattr(ocr,name,g)
for n in ['_cls_votes','_rec_conf','_ocr','_sideways_turn','read_raster','text_turn']: wrap(n)
rows=[json.loads(l) for l in open(r'C:\coding\pdf_table_extractor\data\scan_dev.jsonl',encoding='utf-8')][:int(sys.argv[2])]
t0=time.perf_counter()
for d in rows:
    doc=pdfium.PdfDocument(r'C:\coding\pdf_table_extractor\data/'+d['pdf']); doc._tf_name=os.path.basename(d['pdf'])
    ocr.scan_views(doc,d['page']-1)
print('total',round(time.perf_counter()-t0,1),{k:(N[k],round(v,1)) for k,v in T.items()})
