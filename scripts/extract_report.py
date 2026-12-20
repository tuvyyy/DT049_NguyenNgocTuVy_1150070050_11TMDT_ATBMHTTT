"""Read only the known earlier DOCX. Identify captioned content by its hash and title."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import xml.etree.ElementTree as X
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parents[1]
W='{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
def text(node):
    return ''.join(x.text or '' for x in node.iter(W+'t'))

def extract(docx,index,dest):
    if sha256(docx.read_bytes()).hexdigest()!='126fc850952baf4db35a225c61c5b051300d55298097ef575c5a9710208ee2f3':
        raise ValueError('Different report. Map captions and review rights separately before exporting.')
    with ZipFile(docx) as z:
        body=list(X.fromstring(z.read('word/document.xml')).find(W+'body'))
        media={sha256(z.read(p)).hexdigest():p for p in z.namelist() if p.startswith('word/media/')}
        extracted=0
        for record in index:
            name=record['path']
            digest=record['sha256']
            target=dest/name
            target.parent.mkdir(parents=True,exist_ok=True)
            ids=[i for i,e in enumerate(body) if e.tag==W+'p' and text(e).startswith(("B\u1ea3ng ","H\xecnh ")) and text(e).endswith(record['title'])]
            assert len(ids)==1,record['title']
            if name.endswith('.png'):
                target.write_bytes(z.read(media[digest]))
            else:
                node=next(e for e in body[ids[0]+1:ids[0]+3] if e.tag==W+'tbl')
                matrix=[[text(c) for c in row.findall(W+'tc')] for row in node.findall(W+'tr')]
                flat=' / '.join(' | '.join(row) for row in matrix)
                assert sha256(flat.encode()).hexdigest()==digest,record['title']
                with target.open('w',newline='',encoding='utf-8-sig') as f:
                    csv.writer(f,lineterminator='\n').writerows(matrix)
            extracted+=1
    print('Verified captioned items',extracted)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('docx',type=Path)
    index=ROOT/'docs/report/original_index.csv'
    with index.open(encoding='utf-8-sig') as f:
        extract(ap.parse_args().docx,csv.DictReader(f),ROOT/'build/original')
