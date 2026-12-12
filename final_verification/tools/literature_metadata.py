"""Retrieve publisher-deposited DOI metadata for the DT049 reference matrix."""
from concurrent.futures import ThreadPoolExecutor
import json
from urllib.parse import quote
from urllib.request import Request, urlopen

from common import EVIDENCE, csv_write, write

REFERENCES = {
    1:"10.1016/j.cose.2025.104395", 2:"10.1109/HASE.2017.36", 3:"10.1016/j.cose.2023.103094",
    4:"10.1609/aaai.v35i5.16523", 5:"10.1145/3292500.3330672", 6:"10.1145/3394486.3403392",
    7:"10.3390/s22082886", 8:"10.3390/s23031310", 9:"10.1145/3477314.3507024",
    10:"10.1145/3474718.3474719", 11:"10.1007/978-3-319-71368-7_8", 12:"10.1145/3055366.3055375",
    16:"10.14778/3514061.3514067",17:"10.1145/3447548.3467075",18:"10.1609/aaai.v36i7.20680",
    19:"10.3390/computers15110850",
}


def record(item):
    no,doi=item
    url="https://api.crossref.org/works/"+quote(doi,safe="/")
    with urlopen(Request(url,headers={"User-Agent":"DT049 research verification"}),timeout=45) as r:
        doc=json.load(r)["message"]
    if doc["DOI"].casefold()!=doi.casefold():
        raise ValueError(f"DOI does not match Crossref result {doi}")
    authors="; ".join(" ".join(filter(None,[a.get("given"),a.get("family")])) for a in doc.get("author",[]))
    return dict(reference=no,doi=doc["DOI"],title=doc["title"][0],authors=authors,
                year=doc["published"]["date-parts"][0][0],
                publication=doc.get("container-title",[""])[0],volume=doc.get("volume"),
                issue=doc.get("issue"),pages=doc.get("page"),article_number=doc.get("article-number"),
                source=url)


if __name__=="__main__":
    with ThreadPoolExecutor(max_workers=4) as t:
        rows=list(t.map(record,REFERENCES.items()))
    csv_write("literature_doi_metadata",rows)
    write(EVIDENCE/"literature_metadata_verification.json",dict(verified=len(rows),provider="Crossref",
                                                               original_word_dois=12,new_references_with_doi=4))
    print(f"Verified {len(rows)} Crossref DOIs")
