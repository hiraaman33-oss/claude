exec(open('uv_load.py').read())
import numpy as np, pandas as pd
from openpyxl import load_workbook
from openpyxl.drawing.image import Image
from openpyxl.styles import Font, PatternFill, Alignment
T=pd.read_pickle('uv_T.pkl'); x=data['D1'][0][1]
OUT='/home/user/claude/UV_vis_D1-D6/UV_vis_D1-D6_analysis.xlsx'
T['PS detected (UV)']=['yes (A220 saturated)','yes (A220 saturated)','yes','yes','no - same as D6','reference (blank-like)']
T['phenyl fine structure 249/255/260/269 nm']=['yes','yes','yes','too weak','no','no']
notes=pd.DataFrame({'Finding':['Instrument','Repeats','Baseline','PS signature','Saturation','Dose response','Detection limit (UV)','Scattering','D6 label','Raman vs UV'],'Detail':[
 'PerkinElmer Lambda 950, 200-400 nm, 1 nm step, absorbance.',
 'The 3 files per sample agree within ~0.001 A (above 230 nm): they are repeat scans of the same cuvette, so they show instrument precision, not sample-preparation variability.',
 'D6 (file name: 1 ng/mL) was used as the blank; all "net" values = sample minus D6. D5 and D6 differ by < 0.003 A everywhere.',
 'D1-D3 show the structured polystyrene phenyl band at 249, 255, 260 and ~269 nm with identical shape: this is PS absorbance, not an artefact.',
 'Below ~230 nm D1 and D2 have A > 3 (detector saturated, noisy). Use 260 nm for D1-D3 and 220 nm only for D3-D4.',
 'Net A260: D1 2.06, D2 0.41, D3 0.052, D4 0.0074. Each 10x dilution lowers A260 by only 5-8x (log-log slope ~0.75 instead of 1). Possible reasons: dilution steps not exactly 10x, scattering contribution at high concentration, particle loss/aggregation.',
 'D4 (1 ug/mL) is clearly detected (net A220 0.127, ~30x the 3-sigma noise of 0.004). D5 (0.5 ug/mL) is NOT distinguishable from D6. From D4, a true 0.5 ug/mL should give net A220 ~0.06 - easy to see - so D5 appears to contain far less PS than labelled.',
 'D1 and D2 show a rising background towards short wavelengths (300-400 nm) with exponent ~ -4 to -5, typical of Rayleigh scattering from nanoparticles.',
 'The D6 files are named 1 ng/mL, but D6 was labelled 0.1 ug/mL (100 ng/mL) in the Raman figures. Please check which is correct.',
 'Raman (SERS) detected the PS 1002 cm-1 band in D5 (7 of 20 spots) while UV-vis does not detect D5 at all: SERS is more sensitive locally (hot spots), UV-vis averages the whole cuvette.']})
mean=pd.DataFrame({'Wavelength (nm)':x,**{f'{s} mean':np.mean([y for _,_,y in L],0) for s,L in data.items()},**{f'{s} SD':np.std([y for _,_,y in L],0,ddof=1) for s,L in data.items()}})
raw=pd.DataFrame({'Wavelength (nm)':x,**{n:y for s,L in data.items() for n,_,y in L}})
with pd.ExcelWriter(OUT,engine='openpyxl') as w:
    notes.to_excel(w,sheet_name='Findings',index=False); T.drop(columns=['label']).to_excel(w,sheet_name='Summary',index=False)
    mean.to_excel(w,sheet_name='Mean_spectra',index=False); raw.to_excel(w,sheet_name='All_18_scans',index=False)
wb=load_workbook(OUT)
for ws in wb:
    for c in ws[1]: c.font=Font(bold=True,color='FFFFFF'); c.fill=PatternFill('solid',fgColor='305496'); c.alignment=Alignment(wrap_text=True)
    for col in ws.columns: ws.column_dimensions[col[0].column_letter].width=16
ws=wb['Findings']; ws.column_dimensions['A'].width=22; ws.column_dimensions['B'].width=130
for r in ws.iter_rows(min_row=2): r[1].alignment=Alignment(wrap_text=True,vertical='top')
ws=wb.create_sheet('Figure'); im=Image('/home/user/claude/UV_vis_D1-D6/UV_vis_D1-D6_analysis.png'); im.width,im.height=im.width*.45,im.height*.45; ws.add_image(im,'A1')
wb.save(OUT); print(wb.sheetnames)
