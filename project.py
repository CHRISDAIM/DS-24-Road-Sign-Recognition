import csv,io,zipfile
import numpy as np
from PIL import Image
from sklearn.dummy import DummyClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score,f1_score,recall_score
from common import download,save,load
from image_tools import read_image,feature

IMAGE=True
SAMPLE='example.png'
ROOT='https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/'
def pixels(f):
    with Image.open(f) as im:
        return np.array(im.convert('L').resize((28,28),Image.Resampling.BILINEAR))

def train():
    tr=download(ROOT+'GTSRB-Training_fixed.zip','gt2.zip')
    te=download(ROOT+'GTSRB_Final_Test_Images.zip','ge2.zip')
    lab=download(ROOT+'GTSRB_Final_Test_GT.zip','gy2.zip')
    tr_x=[]; tr_y=[]
    with zipfile.ZipFile(tr) as z:
        for name in z.namelist():
            if name.endswith('.ppm') and int(name.rsplit('_',1)[1].split('.')[0])%4==0:
                tr_x.append(pixels(io.BytesIO(z.read(name))))
                tr_y.append(int(name.split('/')[-2]))
    with zipfile.ZipFile(lab) as labels:
        y=list(csv.DictReader(labels.read('GT-final_test.csv').decode('utf-8').splitlines(),delimiter=';'))
    q=np.array([int(row['ClassId']) for row in y])
    with zipfile.ZipFile(te) as z:
        lookup={p.rsplit('/',1)[-1]:p for p in z.namelist() if p.endswith('.ppm')}
        x=np.array([pixels(io.BytesIO(z.read(lookup[row['Filename']]))) for row in y])
    if set(tr_y)!=set(range(43)) or set(q)!=set(range(43)): raise ValueError('Unexpected class coverage')
    majority=DummyClassifier(strategy='most_frequent').fit(np.zeros((len(tr_y),1)),tr_y)
    linear=LinearSVC(C=1.,dual=False)
    linear.fit(np.array([feature(a) for a in tr_x]),tr_y)
    baseline=majority.predict(np.zeros((len(q),1)))
    masked=x.copy()
    masked[:,9:20,9:20]=0
    results={}
    for name,g in [('majority',baseline)]+[(name,linear.predict(np.array([feature(a) for a in v]))) for name,v in [('clean',x),('simulated_low_light',(x.astype(float)*.27).astype(np.uint8)),('simulated_central_occlusion',masked)]]:
        results[name]={'accuracy':accuracy_score(q,g),'macro_f1':f1_score(q,g,average='macro'),'per_class_recall':recall_score(q,g,average=None).tolist()}
    save(linear)
    Image.fromarray(x[0]).save(SAMPLE)
    return dict(train=len(tr_y),test=len(q),results=results)

def predict(text):
    pix=np.array(read_image(text).convert('L').resize((28,28),Image.Resampling.BILINEAR))
    model=load()
    s=model.decision_function([feature(pix)])[0]
    return dict(class_id=int(model.classes_[s.argmax()]),decision_margin=float(s.max()-sorted(s)[-2]),scope='Cropped signs only; educational, not for any live driving or safety decisions.')
