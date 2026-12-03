## 参考文献

按正文首次出现顺序编号。每条都给出了 DOI 或 PMID，凡本文引用其数值者，
标注了该数值在本论文中的用途（`[用于 §x.y]`），以便复核。
未能取得完整出版信息的条目一律不入表——宁缺不臆造。

[1] Bhadra P, Yan J, Li J, Fong S, Siu SWI. AmPEP: sequence-based prediction of
antimicrobial peptides using distribution patterns of amino acid properties and
random forest. *Scientific Reports*, 2018, 8: 1697.
DOI: 10.1038/s41598-018-19752-w　PMID: 29374199.　[用于 §2.1]

[2] Lawrence TJ, Carper DL, Spangler MK, Carrell AA, Rush TA, Minter SJ, Weston DJ,
Labbé JL. amPEPpy 1.0: a portable and accurate antimicrobial peptide prediction tool.
*Bioinformatics*, 2021, 37(14): 2058–2060.
DOI: 10.1093/bioinformatics/btaa917　PMID: 33135060.　[用于 §2.1、§4.6、§4.7、§6.1]

[3] Santos-Júnior CD, Pan S, Zhao XM, Coelho LP. Macrel: antimicrobial peptide
screening in genomes and metagenomes. *PeerJ*, 2020, 8: e10555.
DOI: 10.7717/peerj.10555　PMID: 33384902.　[用于 §2.1、§4.6、§6.1]

[4] Lin Z, Akin H, Rao R, Hie B, Zhu Z, Lu W, Smetanin N, Verkuil R, Kabeli O,
Shmueli Y, dos Santos Costa A, Fazel-Zarandi M, Sercu T, Candido S, Rives A.
Evolutionary-scale prediction of atomic-level protein structure with a language model.
*Science*, 2023, 379(6637): 1123–1130.
DOI: 10.1126/science.ade2574.　[用于 §2.1、§3.3]

[5] Porto WF, Pires ÁS, Franco OL. Antimicrobial activity predictors benchmarking
analysis using shuffled and designed synthetic peptides. *Journal of Theoretical
Biology*, 2017, 426: 96–103.
DOI: 10.1016/j.jtbi.2017.05.011.　[用于 §2.2]

[6] Szymczak P, et al. BATTLE-AMP: benchmarking antimicrobial peptide predictors.
*Briefings in Bioinformatics*, 2026, 27(6): bbag649.
DOI: 10.1093/bib/bbag649　PMID: 43077408　PMCID: PMC13795343.
[用于 §1、§2.3、§5.5、§6.3]

[7] Ma T, et al. DRAMP 4.0: an open-access data repository dedicated to the clinical
translation of antimicrobial peptides. *Nucleic Acids Research*, 2025, 53(D1):
D403–D410. DOI: 10.1093/nar/gkae1046.　[用于 §3.2]

[8] UniProt Consortium. UniProt: the Universal Protein Knowledgebase in 2025.
*Nucleic Acids Research*, 2025, 53(D1): D609–D617.
DOI: 10.1093/nar/gkae1010　PMID: 39552041.　[用于 §3.2.3、§3.2.4]

[9] Šošić M, Šikić M. Edlib: a C/C++ library for fast, exact sequence alignment using
edit distance. *Bioinformatics*, 2017, 33(9): 1394–1395.
DOI: 10.1093/bioinformatics/btw753.　[用于 §3.2.2]

[10] Fingerhut LCHW, Miller DJ, Strugnell JM, Daly NL, Cooke IR. ampir: an R package
for fast genome-wide prediction of antimicrobial peptides. *Bioinformatics*, 2020,
36(21): 5262–5263. DOI: 10.1093/bioinformatics/btaa653　PMID: 32683445.
[用于 §4.6，记为 unavailable]

[11] Li C, Sutherland D, Hammond SA, et al. AMPlify: attentive deep learning model for
discovery of novel antimicrobial peptides effective against WHO priority pathogens.
*BMC Genomics*, 2022, 23: 77. DOI: 10.1186/s12864-022-08310-4.
[用于 §4.6，记为 unavailable]

[13] Rives A, Meier J, Sercu T, Goyal S, Lin Z, Liu J, Guo D, Ott M, Zitnick CL, Ma J,
Fergus R. Biological structure and function emerge from scaling unsupervised learning to
250 million protein sequences. *PNAS*, 2021, 118(15): e2016239118.
DOI: 10.1073/pnas.2016239118.　[用于 §3.3.1、§4.12（取层假设的来源）]

[12] Ellerbrock R, Valentini A, Paul AC, Mukhopadhyay S, Perelshtein MR. Sequence-based
therapeutic peptide classification with augmented negative sampling. *bioRxiv*, 2026.
DOI: 10.64898/2026.06.07.730473.　[用于 §2.2，仅作方法学参考，未使用其数据]

---

### 关于引用完整性的说明

0. **参考文献按首次出现顺序编号，新增条目插在原编号之前时须重排后续编号。**
   [13] 是 v8/v9 写作期间补入的（取层假设的直接出处），目前排在 [12] 之前；
   最终排版前应按正文首次引用顺序重排全部编号。这一步尚未做，是编辑工作而非内容问题。

1. **未引用任何无法核对的一手数据。** 正文中所有复现或对照的数字都来自本仓库
   `cloud-gpu/results/` 下的 JSON，而非从上述文献中转录。文献只用于说明方法的出处与
   领域背景。

2. **ampir 与 AMPlify 记为 `unavailable` 而非"失败"。** 二者分别只能经 conda-forge 安装、
   或依赖 Keras 2.2.4 / TensorFlow 1.12 / Python 3.6 的历史环境，在当前运行环境
   无法执行。按本文的规范，未运行成功的对照模型不填数字
   （见 `V6_RESULTS_2026-11-30.md` §9 的接口失败记录）。

3. **BATTLE-AMP 的年份。** 该文在 *Briefings in Bioinformatics* 的在线发表日期为
   2026 年 11 月，卷期标注为 2026, 27(6)。本文按其正式卷期引用。

4. **DBAASP 未使用。** 本文需要实验验证的失活肽作为负例，DBAASP 是唯一可能提供该
   数据的来源，但该库在当前环境不可访问（无 API、站点不可达）。因此本文的负例全部
   为弱标签，这一局限已在 §5.5 与 §6.3 明确写出，不用"数据不足"掩盖。
