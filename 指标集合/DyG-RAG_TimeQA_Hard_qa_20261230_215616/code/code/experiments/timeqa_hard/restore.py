"""Restore the two local corpus stores omitted from the delivery archive without a model call."""
import argparse
import hashlib
import json
from pathlib import Path
from .inputs import C, corpus, offline_tokenizer, read, require, sha


def restore(run):
    offline_tokenizer()
    d=run/'provenance/build/index'
    meta=read(run/'run.json')
    require(meta['task_id']==C['task_id'] and meta['release']['manifest_sha256']==C['manifest_sha256'],
            'Wrong TimeQA release')
    docs,chunks=corpus()
    for name,obj in [('kv_store_full_docs.json',docs),('kv_store_text_chunks.json',chunks)]:
        path=d/name
        h=meta['index_sha256'][name]
        if not path.exists():
            raw=json.dumps(obj,indent=2,ensure_ascii=False)
            for newline in ('\r\n','\n'):
                data=raw.replace('\n',newline).encode()
                if hashlib.sha256(data).hexdigest()==h:
                    with path.open('xb') as f:
                        f.write(data)
                    break
        require(path.exists() and sha(path)==h,'Source store mismatch: '+name)
    print('Verified corpus stores',d)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir',type=Path)
    restore(parser.parse_args().run_dir)
