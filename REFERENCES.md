# BioTrace — Verified References

> Only entries with a real source URL retrieved during this project belong here. Items with unverified author lists are flagged. Never invent an author, title, year, venue or result. Source review: BT-LIT-1, 2026-12-06.

## Conventions

- Key: `[FirstAuthorYear]`.
- Fields: authors, title, year, venue, URL, relevance.
- `AUTHORS UNVERIFIED` means the title/venue/URL were checked but the byline was not read from a primary page. Do not cite these authors without a second check.

## A. Protein language models and benchmarks

- **[Rives2021]** Rives A, Meier J, Sercu T, et al. *Biological structure and function emerge from scaling unsupervised learning to 250 million protein sequences* (ESM-1b). PNAS 118(15):e2016239118, 2021. https://www.pnas.org/doi/10.1073/pnas.2016239118 (PMID 33876751). Foundational PLM evidence.
- **[Elnaggar2022]** Elnaggar A, Heinzinger M, Dallago C, et al. *ProtTrans: Toward Understanding the Language of Life Through Self-Supervised Learning*. IEEE TPAMI 44(10):7112-7127, 2022. https://ieeexplore.ieee.org/document/9477085 ; arXiv:2007.06225. ProtBERT/ProtT5 baseline family.
- **[Lin2023]** Lin Z, Akin H, Rao R, Hie B, et al., Rives A. *Evolutionary-scale prediction of atomic-level protein structure with a language model* (ESM-2/ESMFold). Science 379(6637):1123-1130, 2023. https://www.science.org/doi/10.1126/science.ade2574 (PMID 36927031). Target model family; exact pretraining corpus/order not released.
- **[Rao2019]** Rao R, Bhattacharya S, Thomas N, et al. *Evaluating Protein Transfer Learning with TAPE*. NeurIPS 32, 2019. https://proceedings.neurips.cc/paper/2019/hash/37f65c068b7723cd7809ee2d31d7861c-Abstract.html ; arXiv:1906.08230. Holds out ~1% of Pfam families; identity filtering precedent.
- **[Meier2021]** Meier J, Rao R, Verkuil R, Liu Q, Sercu T, Rives A. *Language models enable zero-shot prediction of the effects of mutations on protein function* (ESM-1v). NeurIPS 34, 2021. https://proceedings.neurips.cc/paper/2021/file/f51338d736f95dd42427296047067694-Paper.pdf. Zero-shot masked-marginal scoring.
- **[Dallago2021]** Dallago C, Mou J, Johnston KE, Wittmann BJ, Bhattacharya S, Goldman B, Madani A, Yang KK. *FLIP: Benchmark tasks in fitness landscape inference for proteins*. NeurIPS Datasets & Benchmarks, 2021. https://openreview.net/forum?id=p2dMLEwL8tF. Extrapolative splits used in our design.
- **[Notin2022]** Notin P, Dias M, Frazer J, Marchena-Hurtado J, Gomez AN, Marks DS, Gal Y. *Tranception: Protein Fitness Prediction with Autoregressive Transformers and Inference-time Retrieval*. ICML, PMLR 162:16990-17017, 2022. https://proceedings.mlr.press/v162/notin22a.html ; arXiv:2205.13760. Introduces ProteinGym.
- **[Notin2023]** Notin P, Kollasch AW, Ritter D, van Niekerk L, et al., Marks DS. *ProteinGym: Large-scale benchmarks for protein fitness prediction and design*. NeurIPS Datasets & Benchmarks, 2023. https://proteingym.org/ ; https://github.com/OATML-Markslab/ProteinGym. **Exact pagination/author order and the bioRxiv DOI 10.1101/2023.12.07.570727 NEED VERIFICATION from bioRxiv.** Live benchmark states 217 DMS substitution assays, ~2.7M missense variants, 74 indel assays (~300k mutants), 2,525 clinical proteins; the earlier ICML-era version had 87 assays / ~1.5M variants.
- **[Verkuil2022]** Verkuil R, Kabeli O, Du Y, Wicky BIM, Milles S, Dauparas J, Baker D, Ovchinnikov S, Sercu T, Rives A. *Language models generalize beyond natural proteins*. bioRxiv, 2022. https://www.biorxiv.org/content/10.1101/2022.12.21.521521v1. Novelty claim resting on BLAST non-matches; attribution-audit candidate (G5, deprioritised).

## B. Homology leakage and memorisation

- **[Kabir2024]** Kabir S, Moldwin A, Bromberg Y, Shehu A. *In the twilight zone of protein sequence homology: do protein language models learn protein structure?* Bioinformatics Advances 4(1):vbae119, 2024. https://doi.org/10.1093/bioadv/vbae119 (PMID 39183802). Reports ~7.6% average AUROC loss from 95% to 10% max-identity; weak below ~30-35%.
- **[Bernett2024]** Bernett J, Blumenthal D, List M. *Cracking the black box of deep sequence-based protein-protein interaction prediction*. Briefings in Bioinformatics 25(2):bbae076, 2024. https://academic.oup.com/bib/article/25/2/bbae076/7634638. Random-split overlap can fully explain reported PPI accuracy; controlled splits collapse performance.
- **[Hermann2024]** Hermann I, Fiedler F, Nguyen HT, Nowicka M, Bartoszewicz S. *Beware of Data Leakage from Protein LLM Pretraining*. PMLR 261 (MLCB):106-116, 2024. https://proceedings.mlr.press/v261/hermann24a.html. Retraining-based leakage estimate: 11.1% mean change in melting-point performance.
- **[Kapoor2023]** Kapoor S, Narayanan A. *Leakage and the reproducibility crisis in machine-learning-based science*. Patterns 4(9):100804, 2023. https://doi.org/10.1016/j.patter.2023.100804 (PMID 37720327). General taxonomy of leakage.
- **[DataSAIL2025]** *Data splitting to avoid information leakage with DataSAIL*. Nature Communications, 2025. https://www.nature.com/articles/s41467-025-58606-8. **AUTHORS UNVERIFIED.** Similarity-aware partitioning tool.
- **[GraphPart2023]** *GraphPart: homology partitioning for biological sequence analysis*. NAR Genomics & Bioinformatics 5(4):lqad088, 2023. https://academic.oup.com/nargab/article/5/4/lqad088/7318077. **AUTHORS UNVERIFIED.** Homology-preserving partitioning.
- **[SpanSeq2024]** *SpanSeq: similarity-based sequence data splitting method for improved development and assessment of deep learning projects*. NAR Genomics & Bioinformatics 6(3):lqae106, 2024. https://academic.oup.com/nargab/article/6/3/lqae106/7734174. **AUTHORS UNVERIFIED.**
- **[LeakPPI2024]** *Revealing data leakage in protein interaction benchmarks*. arXiv:2404.10457, 2024/25. https://arxiv.org/html/2404.10457. **AUTHORS UNVERIFIED; preprint status unconfirmed.**
- **[RAPM2025]** *Rethinking Text-based Protein Understanding: Retrieval or LLM?* (IDEA-XL, RAPM). EMNLP 2025 main. https://aclanthology.org/2025.emnlp-main.1211.pdf ; arXiv:2505.20354. **AUTHORS UNVERIFIED.** Retrieval-level leakage in protein-text benchmarks.

## C. Data attribution and influence

- **[Koh2017]** Koh PW, Liang P. *Understanding Black-box Predictions via Influence Functions*. ICML, PMLR 70:1885-1894, 2017. https://proceedings.mlr.press/v70/koh17a.html ; arXiv:1703.04730. Classical influence; fragile under non-convexity.
- **[Pruthi2020]** Pruthi G, Liu H, Kale S, Sundararajan M. *Estimating Training Data Influence by Tracing Gradient Descent* (TracIn). NeurIPS 33, 2020. https://proceedings.neurips.cc/paper_files/paper/2020/hash/e6385d39ec9394f2f3a354d9d2b88eec-Abstract.html ; arXiv:2002.08484. Checkpoint-trajectory scores without second derivatives.
- **[Ilyas2022]** Ilyas A, Park S, Engstrom L, Leclerc G, Madry A. *Datamodels: Understanding Predictions with Data and Data with Predictions*. ICML, PMLR 162:9525-9587, 2022. https://proceedings.mlr.press/v162/ilyas22a.html ; arXiv:2202.00622. Requires many retrainings — infeasible for ESM-2.
- **[Swayamdipta2020]** Swayamdipta S, Schwartz R, Lourie N, Wang Y, Hajishirzi H, Smith NA, Choi Y. *Dataset Cartography: Mapping and Diagnosing Datasets with Training Dynamics*. EMNLP, pp.9275-9293, 2020. https://aclanthology.org/2020.emnlp-main.746. Training-dynamics proxies from one run.
- **[Gordon2025]** Gordon G, Lu X, Abbeel P. *Protein Language Model Fitness is a Matter of Preference*. ICLR 2025. https://proceedings.iclr.cc/paper_files/paper/2025/hash/62cf81a87f367758cebabce08e8d40d8-Abstract-Conference.html ; bioRxiv 10.1101/2024.10.03.616542. **CLOSEST PRIOR ART.** EK-FAC/Kronfluence influence on ESM-2; power-law homology tail; unsupervised fine-tuning on low-likelihood regions (mean weighted activity 0.441 -> 0.461 at epsilon=-1.4). Does NOT predict benchmark-level performance, attach calibrated uncertainty, or use homolog-controlled splits. BioTrace must be positioned against this explicitly.
- **[PruningBioFM2025]** *Investigating Data Pruning for Pretraining Biological Foundation Models at Scale*. arXiv:2512.12932, 2025. https://arxiv.org/html/2512.12932. **AUTHORS UNVERIFIED; preprint.** Influence-guided coreset pruning for BioFMs; limits novelty of naive attribution-guided selection.

## D. Reliability and uncertainty

- **[CPEC2024]** *Leveraging conformal prediction to annotate enzyme function space with limited false positives* (CPEC). PLOS Computational Biology 20(5):e1012135, 2024. https://doi.org/10.1371/journal.pcbi.1012135. **AUTHORS UNVERIFIED.** Already validates across sequence-identity strata to the fine-tuning set (not pretraining corpus); direct ancestor for any conformal claim.
- **[Kermut2024]** Groth FT, Kerrn J, Olsen LR, Salomon J, Boomsma W. *Kermut: Composite kernel regression for protein variant effects*. NeurIPS 37, 2024. https://proceedings.neurips.cc/paper_files/paper/2024/file/34547650b2ca69d91f3b3c3ae8b21962-Paper-Conference.pdf ; arXiv:2407.00002. Notes uncertainty metrics are rarely reported; provides GP posterior variance.

## Verification notes

- ProteinGym 2023 exact citation metadata still needs a direct check on bioRxiv/NeurIPS proceedings before the manuscript is final.
- Author strings for DataSAIL, GraphPart, SpanSeq, leaky-PPI, RAPM, pruning-BioFM and CPEC were not read from a primary byline page. Cite by title/DOI until verified.
- ESM-2's exact pretraining corpus and checkpoint order are not public **[Lin2023]** — a hard limitation for any pretraining-corpus attribution claim.
- No peer-reviewed paper was found that performs attribution-guided *benchmark auditing* of PLMs after searching benchmark, leakage and attribution vocabularies. Absence of evidence is not proof of absence.
