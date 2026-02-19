#!/usr/bin/env python
#-*-coding:utf-8-*-

"""
displayNumodisConfig.py is dictionnary of displayNumodis_xxx.py arguments
theorically linux/windows compatible

note:
  to get tuning arguments of some displayNumodis_xxx.py
  displayNumodisConfig.py possibly exists in parent of res directory (for example: dat/benchmark/FrankRead)
  which is a modified file copy of dictionnary displayNumodisConfig found in users displayNumodis_xxx.py.
  displayNumodisConfig dict in displayNumodis_xxx.py contains defaults usable tuning arguments.
  displayNumodisConfig dict in this file contains current local tuning arguments.

WARNING:
  used through main script displayNumodis.py
"""

displayNumodisConfig = {
  "import_xxx": "displayNumodis_001", #as reference
  "typeDisplay": "displayBenchmark",
  "animationScene": True,
  "title": "Numodis Display FranckRead",
  "otherArgument": "hello FranckRead",
}


