import numpy as np, glob, os
U='/root/.claude/uploads/a2c2f359-63aa-5c06-a173-74003b657340/'
FILES=[('SiNW (20–70°)','38ea70be-SiNW_Hira_5_70_02.ASC'),('Ag/SiNW (5–70°, scan 3)','673fecfb-Ag_Si_Hira_5_70_03.ASC'),
       ('Ag/SiNW (20–70°)','a495faa6-AgSiNw_Hira_20_70.ASC'),('Ag/SiNW (20–70°, scan 2)','d4670fe5-Ag_Si_Hira_20_70_02.ASC'),('Ag/SiNW (20–70°, scan 3)','4c1b6f15-Ag_Si_Hira_20_70_03.ASC')]
def load(f):
    a=np.loadtxt(U+f); return a[:,0],a[:,1]
