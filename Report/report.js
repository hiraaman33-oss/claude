const fs=require('fs');
const {Document,Packer,Paragraph,TextRun,HeadingLevel,Table,TableRow,TableCell,WidthType,ShadingType,AlignmentType,ImageRun,LevelFormat,PageBreak,BorderStyle,Footer,PageNumber}=require('docx');
const J=JSON.parse(fs.readFileSync('uv_report.json','utf8'));
const F='Arial';
const P=(t,o={})=>new Paragraph({spacing:{after:120},...o,children:(Array.isArray(t)?t:[t]).map(x=>typeof x==='string'?new TextRun({text:x,font:F,size:22}):x)});
const B=(t)=>new TextRun({text:t,bold:true,font:F,size:22});
const bul=(t)=>new Paragraph({numbering:{reference:'b',level:0},spacing:{after:80},children:(Array.isArray(t)?t:[t]).map(x=>typeof x==='string'?new TextRun({text:x,font:F,size:22}):x)});
const H1=(t)=>new Paragraph({heading:HeadingLevel.HEADING_1,children:[new TextRun(t)]});
const H2=(t)=>new Paragraph({heading:HeadingLevel.HEADING_2,children:[new TextRun(t)]});
const cap=(t)=>new Paragraph({spacing:{after:200},children:[new TextRun({text:t,italics:true,font:F,size:18,color:'444444'})]});
const border={style:BorderStyle.SINGLE,size:4,color:'BBBBBB'};
function table(head,rows,widths,fs=18){
  const W=widths.reduce((a,b)=>a+b,0);
  const cell=(t,i,h)=>new TableCell({width:{size:widths[i],type:WidthType.DXA},borders:{top:border,bottom:border,left:border,right:border},
    shading:h?{type:ShadingType.CLEAR,fill:'305496',color:'auto'}:undefined,margins:{top:40,bottom:40,left:80,right:80},
    children:[new Paragraph({children:[new TextRun({text:String(t),font:F,size:fs,bold:!!h,color:h?'FFFFFF':'000000'})]})]});
  return new Table({width:{size:W,type:WidthType.DXA},columnWidths:widths,rows:[new TableRow({tableHeader:true,children:head.map((t,i)=>cell(t,i,true))}),...rows.map(r=>new TableRow({children:r.map((t,i)=>cell(t,i,false))}))]});
}
const img=(f,w)=>{const b=fs.readFileSync(f);const s=require('child_process').execSync(`python3 -c "from PIL import Image;i=Image.open('${f}');print(i.size[0],i.size[1])"`).toString().trim().split(' ').map(Number);
  return new Paragraph({alignment:AlignmentType.CENTER,spacing:{after:80},children:[new ImageRun({type:'png',data:b,transformation:{width:w,height:Math.round(w*s[1]/s[0])}})]});};
const UV='/home/user/claude/UV_vis_D1-D6/UV_vis_D1-D6_analysis.png', RZ='/home/user/claude/Concentration_series_D1-D6/PS_D1-D6_1001_zoom.png';
const body=[
 new Paragraph({heading:HeadingLevel.TITLE,children:[new TextRun('UV-vis analysis of 20 nm polystyrene nanoparticle dilutions (D1–D6)')]}),
 P([new TextRun({text:'Comparison with SERS detection on AgSiNW · December 2026',font:F,size:22,color:'555555'})]),
 H1('Summary'),
 bul([B('PS is identified by UV-vis. '),'D1–D3 show the structured polystyrene phenyl band (249, 255, 260, ~269 nm) with identical shape.']),
 bul([B('UV-vis detects PS down to D4 (1 µg/mL). '),'Net absorbance at 220 nm is 0.127, about 30× the 3σ noise floor (0.004).']),
 bul([B('D5 (0.5 µg/mL) is not detected. '),'It is indistinguishable from D6, although a true 0.5 µg/mL should give ~0.06 at 220 nm. D5 probably contains much less PS than labelled.']),
 bul([B('The response is sub-linear. '),'Each 10× dilution lowers A260 by only 5–8× (log-log slope ≈ 0.75).']),
 bul([B('SERS is more sensitive than UV-vis. '),'The PS 1002 cm⁻¹ Raman band was found in D5 (0.5 µg/mL); UV-vis sees nothing in D5.']),
 H1('1. Samples and measurement'),
 P('Six dilutions of 20 nm polystyrene (PS) nanoparticles in water were measured on a PerkinElmer Lambda 950 spectrophotometer from 200 to 400 nm in 1 nm steps (absorbance mode). Each sample was scanned three times.'),
 table(['Sample','Nominal concentration','Particles / mL (20 nm PS)','Data file prefix'],[
  ['D1','1000 µg/mL','2.3 × 10¹⁴','D1_1mg_ml'],['D2','100 µg/mL','2.3 × 10¹³','D2_100ug_ml'],['D3','10 µg/mL','2.3 × 10¹²','D3_10ug_ml'],
  ['D4','1 µg/mL','2.3 × 10¹¹','D4_1ug_ml'],['D5','0.5 µg/mL','1.1 × 10¹¹','D5_0_5ug_ml'],['D6','1 ng/mL (file name) – see Section 5','–','D6_1ng_ml']],[1100,2600,2600,2726]),
 cap('Table 1. Samples. Particle numbers assume 20 nm spheres with PS density 1.05 g/cm³.'),
 H2('Data treatment'),
 bul('The three scans per sample were averaged. They agree within ~0.001 absorbance units above 230 nm, i.e. they are repeat scans of the same cuvette and show instrument precision, not preparation variability.'),
 bul('D6 was used as the blank: "net" absorbance = sample minus D6.'),
 bul('Values above 3 absorbance units (D1 and D2 below ~230 nm) are detector-saturated and were not used.'),
 bul('Detection limit criterion: net absorbance > 3σ of the blank scans (0.0035 at 260 nm, 0.0042 at 220 nm).'),
 new Paragraph({children:[new PageBreak()]}),
 H1('2. Results'),
 img(UV,620),
 cap('Figure 1. (a) Mean UV-vis spectra; grey region = saturated. (b) 240–290 nm normalised at 260 nm, showing the PS fine structure. (c) Net absorbance at 260 and 220 nm vs. nominal concentration (log-log); open symbol = not detected. (d) 290–400 nm scattering tail (log scale).'),
 table(['Sample','A220 (mean ± SD)','A260 (mean ± SD)','Net A260','Net A220','A300','A400'],J.summary,[1900,1500,1500,1000,1000,1000,1026],16),
 cap('Table 2. Absorbance at key wavelengths (mean ± SD of 3 scans). Net = sample minus D6. "sat." = saturated.'),
 H1('3. Discussion'),
 H2('3.1 PS signature'),
 P('D1, D2 and D3 show the vibronic fine structure of the polystyrene phenyl ring (B-band) at 249, 255, 260 and ~269 nm (Figure 1b). Normalised at 260 nm the three curves overlap, so the absorbance at 240–275 nm is due to PS and not to the dispersant or the solvent.'),
 H2('3.2 Concentration response'),
 P('Net absorbance at 260 nm falls from 2.06 (D1) to 0.41 (D2), 0.052 (D3) and 0.0074 (D4). The log-log slope is about 0.75 instead of 1: every 10× dilution lowers the signal only 5–8×. Possible causes are dilution steps that are not exactly 10×, an extra light-scattering contribution at high concentration (Section 3.4), and particle loss or aggregation. The signal nevertheless increases monotonically over three orders of magnitude.'),
 H2('3.3 Detection limit and the D5 discrepancy'),
 P('D4 (1 µg/mL) is clearly detected at both 220 nm (0.127) and 260 nm (0.0074). D5 (0.5 µg/mL) gives –0.003 at 220 nm, i.e. the same as D6. Halving the D4 concentration should give ~0.06 at 220 nm, about 15× the noise floor, so D5 should have been easy to see. D5 therefore appears to contain far less PS than its label – possibly a dilution error, adsorption of particles to the tube walls, or settling. The UV-vis detection limit for these samples lies between 0.5 and 1 µg/mL.'),
 H2('3.4 Light scattering'),
 P('Between 300 and 400 nm, where PS does not absorb, D1 and D2 show a background that rises towards short wavelength with an exponent of about –4 to –5 (Figure 1d). This is Rayleigh scattering from dispersed nanoparticles and confirms that the particles are suspended. It also adds to the apparent absorbance at 260 nm for D1 and D2.'),
 H2('3.5 Comparison with SERS on AgSiNW'),
 P('Mean SERS spectra of the same dilutions (CaF₂-matched spectra from Raman maps) show the PS ring-breathing band at 1002 cm⁻¹ down to D5:'),
 table(['Sample','Spectra averaged','1002 band (cm⁻¹)','Height (counts)','S/N','PS detected'],J.raman,[2600,1300,1300,1300,900,1626],17),
 cap('Table 3. PS 1002 cm⁻¹ band in the mean SERS spectra. D6 here is the sample labelled 0.1 µg/mL in the Raman data set.'),
 img(RZ,250),
 cap('Figure 2. Zoom on the PS 1002 cm⁻¹ band in the mean SERS spectra (CaF₂ reference scaled ×0.25).'),
 P('SERS detects PS in D5, where UV-vis does not. This is consistent with the two techniques: SERS probes individual particles that sit in plasmonic hot spots, while UV-vis averages over the whole cuvette. On these data, UV-vis detects PS down to 1 µg/mL and SERS down to 0.5 µg/mL. The SERS band height does not scale with concentration, because only spots that contained PS were averaged; it should not be used as a calibration.'),
 H1('4. Conclusions'),
 bul('UV-vis identifies the 20 nm PS particles by their phenyl fine structure (249–269 nm) and their scattering tail.'),
 bul('UV-vis detection limit: between 0.5 and 1 µg/mL (D4 detected, D5 not).'),
 bul('The dilution series is not linear (slope ≈ 0.75); quantitative use requires a fresh, gravimetrically controlled calibration.'),
 bul('SERS on AgSiNW reaches lower concentrations (0.5 µg/mL) than UV-vis.'),
 H1('5. Points to check'),
 bul([B('D6 concentration: '),'the UV-vis files are named 1 ng/mL, while the Raman data set labels D6 as 0.1 µg/mL (100 ng/mL). One of the two labels is wrong.']),
 bul([B('D5: '),'re-measure a freshly prepared 0.5 µg/mL sample to see whether the missing UV signal is a preparation problem.']),
 bul([B('Replicates: '),'prepare three independent dilutions per concentration (not three scans of one cuvette) to obtain error bars that include preparation.']),
 new Paragraph({children:[new PageBreak()]}),
 H1('Appendix A. Mean UV-vis spectra (every 5 nm)'),
 P('Absorbance, mean of three scans. Full 1 nm data for all 18 scans: UV_vis_D1-D6_analysis.xlsx.'),
 table(['λ (nm)',...J.samples],J.spectra,[1000,1340,1340,1340,1340,1340,1326],16),
 cap('Table A1. ">3" = saturated values (not used).'),
 H1('Appendix B. Data files'),
 P('Raw files (PerkinElmer .asc): '+J.files.join(', ')+'.'),
 P('Processed data and figures: UV_vis_D1-D6/UV_vis_D1-D6_analysis.xlsx (Findings, Summary, Mean_spectra, All_18_scans, Figure) and Concentration_series_D1-D6/PS_D1-D6_concentration_series.xlsx (Raman).'),
];
const doc=new Document({creator:'Claude',title:'UV-vis analysis of PS dilutions D1-D6',
 styles:{default:{document:{run:{font:F,size:22}}},paragraphStyles:[
  {id:'Title',name:'Title',basedOn:'Normal',run:{font:F,size:40,bold:true,color:'1F2A44'},paragraph:{spacing:{before:0,after:120},keepNext:true}},
  {id:'Heading1',name:'Heading 1',basedOn:'Normal',next:'Normal',quickFormat:true,run:{font:F,size:30,bold:true,color:'1F2A44'},paragraph:{spacing:{before:300,after:120},keepNext:true,outlineLevel:0}},
  {id:'Heading2',name:'Heading 2',basedOn:'Normal',next:'Normal',quickFormat:true,run:{font:F,size:24,bold:true,color:'305496'},paragraph:{spacing:{before:200,after:80},keepNext:true,outlineLevel:1}}]},
 numbering:{config:[{reference:'b',levels:[{level:0,format:LevelFormat.BULLET,text:'•',alignment:AlignmentType.LEFT,style:{paragraph:{indent:{left:540,hanging:270}}}}]}]},
 sections:[{properties:{page:{margin:{top:1134,bottom:1134,left:1134,right:1134}}},
  footers:{default:new Footer({children:[new Paragraph({alignment:AlignmentType.CENTER,children:[new TextRun({children:['Page ',PageNumber.CURRENT],font:F,size:16,color:'777777'})]})]})},
  children:body}]});
Packer.toBuffer(doc).then(b=>{fs.writeFileSync('/home/user/claude/Report/PS_UV-vis_D1-D6_report.docx',b);console.log('ok')});
