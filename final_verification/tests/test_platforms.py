"""Runtime policy tests independent of the host CPU topology."""
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/usad_w30'))
from cpu_policy import configure
spec=importlib.util.spec_from_file_location('audit_platform',ROOT/'audit_final/verify_reproducibility.py')
audit=importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)
CONF={'cpu_affinity':[0,2,4,6], 'cpu_threads':4}


class Process:
    def __init__(self, cpus):
        self.cpus=list(cpus)

    def cpu_affinity(self, target=None):
        if target is not None:
            assert target and set(target)<=set(self.cpus)
            self.cpus=list(target)
        return self.cpus


class Platforms(unittest.TestCase):
    def check(self, cpus, target):
        proc=Process(cpus)
        preview=configure(proc,CONF,apply=False)
        self.assertEqual(proc.cpus,list(cpus))
        self.assertEqual(preview['selected'],target)
        self.assertEqual(configure(proc,CONF,apply=True)['effective'],target)
        self.assertEqual(CONF['cpu_affinity'],[0,2,4,6])

    def test_one(self): self.check(range(1),[0])
    def test_two(self): self.check(range(2),[0,1])
    def test_four(self): self.check(range(4),[0,1,2,3])
    def test_eight(self): self.check(range(8),[0,2,4,6])
    def test_sparse(self): self.check([1,3,7,9,12],[1,3,7,9])

    def test_missing(self):
        self.assertEqual(configure(object(),CONF,apply=True)['policy'],'OS-managed')

    def test_unsupported(self):
        with patch.object(Process,'cpu_affinity',side_effect=NotImplementedError):
            self.assertEqual(configure(Process([]),CONF,apply=True)['policy'],'OS-managed')

    def test_bash_posix(self):
        with patch.object(audit.shutil,'which',return_value='/usr/bin/bash'):
            self.assertEqual(audit.find_bash('posix').as_posix(),'/usr/bin/bash')

    def test_bash_windows(self):
        with patch.object(Path,'is_file',return_value=True):
            self.assertTrue(audit.find_bash('nt').as_posix().endswith('Git/bin/bash.exe'))
