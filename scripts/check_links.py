"""Validate local Markdown links, images, reference links, HTML attributes and anchors."""
import csv
import os
import re
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT=Path(__file__).resolve().parents[1]
IGNORE={'.git','.venv','__pycache__','build','runs-local','data','node_modules','.replay'}
def scan(root=ROOT):
    root=root.resolve()
    paths={p.relative_to(root).as_posix() for p in root.rglob('*')
           if not IGNORE.intersection(p.relative_to(root).parts)}
    paths.add('.')
    for n in sorted(paths):
        if not n.lower().endswith(('.md','.html','.htm','.rst')):continue
        for i,line in enumerate((root/n).read_text(encoding='utf-8-sig').splitlines(),1):
            line=re.sub(r'<!--.*?-->','',line)
            links=re.findall(r'\]\(\s*<?([^)\s>]+)>?(?:\s+["\x27].*?["\x27])?\s*\)',line)
            links+=re.findall(r'(?i)(?:href|src)\s*=\s*["\x27]([^"\x27]+)',line)
            links+=re.findall(r'^\s*\[[^\]]+\]:\s*<?([^\s>]+)',line)
            for href in links:
                url=urlsplit(href)
                if url.scheme and url.scheme!='file' or href.startswith('//'):continue
                raw=unquote(url.path)
                filelink=url.scheme=='file'
                rel=raw.split('/DT049/',1)[-1] if filelink else raw
                if filelink and raw.endswith('/DT049'):rel='.'
                if filelink:target=rel
                else:target=os.path.normpath(os.path.join(os.path.dirname(n),rel) if rel else n).replace('\\','/')
                reason='file-uri' if filelink else 'missing' if target not in paths else ''
                if reason=='missing' and target.casefold() in {v.casefold() for v in paths}:reason='case'
                if not reason and url.fragment and target.endswith('.md'):
                    body=(root/target).read_text(encoding='utf-8-sig')
                    anchors=[re.sub(r'[^\w \-]','',h.strip().lower()).replace(' ','-') for h in re.findall(r'^#+\s+(.+)$',body,re.M)]
                    if unquote(url.fragment) not in anchors and not re.search(r'(?:id|name)=["\x27]'+re.escape(url.fragment)+r'["\x27]',body):reason='anchor'
                yield dict(document=n,line=i,target=target,issue=reason)
if __name__=='__main__':
    items=list(scan())
    wrong=[v for v in items if v['issue']]
    for item in wrong:print(item['document'],item['line'],item['issue'])
    print(f'{len(items)} internal links, {len(wrong)} unresolved')
    sys.exit(int(bool(wrong)))
