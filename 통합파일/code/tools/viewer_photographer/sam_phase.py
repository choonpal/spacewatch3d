"""Run the unmodified SAM worker, deferring only its ProPainter subprocesses.

The original main function runs intact; models are not simultaneously resident
in its child process. The controller executes every deferred command afterwards.
"""
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

root=Path(sys.argv[1]);pointer=root/'active_photographer.txt'
folder=root/(pointer.read_text().strip() if pointer.exists() else 'photographer')
sys.path.insert(0,str(root/'original_models'))
module=runpy.run_path(str(root/'original_models/gpu_worker.py'),run_name='original_sam_worker')
commands=[]
def defer(command,**options):
    if len(command)!=4 or Path(command[1]).name!='propainter_stage.py' or Path(command[2])!=folder:
        raise RuntimeError('Unexpected original worker subprocess')
    commands.append(command)
module['main'].__globals__['subprocess']=SimpleNamespace(run=defer,STDOUT=-2)
sys.argv=[str(root/'original_models/gpu_worker.py'),str(folder)]
module['main']()
expected=len(json.loads((folder/'plan.json').read_text())['clips'])
if len(commands)!=expected:raise RuntimeError('Not every ProPainter phase was scheduled')
(folder/'deferred-propainter.json').write_text(json.dumps(commands,indent=2)+'\n')
