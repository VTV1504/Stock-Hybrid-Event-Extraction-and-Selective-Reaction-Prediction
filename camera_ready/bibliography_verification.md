# Bibliography verification

Verified against primary publisher, conference, author-preprint or software-project records on 2026-11-12. All 15 citation keys resolve in the compiled document. Bibliographic metadata does not establish the correctness of this study's extraction, benchmark or deployed model checkpoint.

| Key | Verified authors and source | Verification record |
| --- | --- | --- |
| brown1985 | Stephen J. Brown; Jerold B. Warner. Journal of Financial Economics 14(1), 3-31, 1985 | [Publisher DOI](https://doi.org/10.1016/0304-405X(85)90042-X) |
| mackinlay1997 | A. Craig MacKinlay. Event Studies in Economics and Finance. Journal of Economic Literature 35(1), 13-39, 1997 | Original article, university-hosted copy; journal/volume/pages checked on the article itself. No unverified DOI added. |
| tran2017 | Quoc Trung Tran. Asian Academy of Management Journal of Accounting and Finance 13(2), 69-94, 2017 | [Journal record](https://ejournal.usm.my/aamjaf/article/view/aamjaf_vol13-no2-2017_4) |
| jacobs2020 | Gilles Jacobs; Veronique Hoste. Extracting Fine-Grained Economic Events from Business News, 235-245 | [ACL Anthology](https://aclanthology.org/2020.fnp-1.36/) |
| huang2024 | Yusheng Huang; Ning Hu; Kunping Li; Nan Wang; Zhouhan Lin. Extracting Financial Events from Raw Texts via Matrix Chunking, 7035-7044 | [ACL Anthology](https://aclanthology.org/2024.lrec-main.617/) |
| gemma2024 | Gemma Team. Gemma: Open Models Based on Gemini Research and Technology, 2024 | [Author preprint](https://arxiv.org/abs/2403.08295) |
| breiman2001 | Leo Breiman. Random Forests. Machine Learning 45, 5-32, 2001 | [Publisher](https://link.springer.com/article/10.1023/A:1010933404324) |
| chen2016 | Tianqi Chen; Carlos Guestrin. XGBoost: A Scalable Tree Boosting System, KDD 2016, 785-794 | [Author preprint and linked ACM DOI](https://arxiv.org/abs/1603.02754) |
| lopez2018 | Marcos Lopez de Prado. Advances in Financial Machine Learning, Wiley, 2018 | [Publisher](https://www.wiley.com/en-in/shop/general-finance-investments/advances-in-financial-machine-learning-p-9781119482086) |
| elyaniv2010 | Ran El-Yaniv; Yair Wiener. JMLR 11(53), 1605-1641, 2010 | [Journal record](https://www.jmlr.org/papers/v11/el-yaniv10a.html) |
| guo2017 | Chuan Guo; Geoff Pleiss; Yu Sun; Kilian Q. Weinberger. ICML/PMLR 70, 1321-1330, 2017 | [Proceedings](https://proceedings.mlr.press/v70/guo17a.html) |
| ovadia2019 | Yaniv Ovadia; Emily Fertig; Jie Ren; Zachary Nado; D Sculley; Sebastian Nowozin; Joshua V. Dillon; Balaji Lakshminarayanan; Jasper Snoek. NeurIPS 2019 | [Author preprint](https://arxiv.org/abs/1906.02530) |
| yueguo2023 | Yue Guo; Chenxi Hu; Yi Yang. EMNLP 2023, 1029-1038 | [ACL Anthology](https://aclanthology.org/2023.emnlp-main.65/) |
| vnstock | Thinh Vu, vnstock software repository | [Official project](https://github.com/thinh-vu/vnstock) |
| cafef | CafeF financial-news/data portal | [Portal](https://cafef.vn/) |

MacKinlay original article copy inspected: [Athens University of Economics and Business course repository](https://eclass.aueb.gr/modules/document/file.php/ODE289/%CE%91%CE%A1%CE%98%CE%A1%CE%91%20-%20%CE%94%CE%97%CE%9C%CE%9F%CE%A3%CE%99%CE%95%CE%A5%CE%A3%CE%95%CE%99%CE%A3/%CE%94%CE%99%CE%91%CE%9B%CE%95%CE%9E%CE%97%201%20-%202/EFFICIENT%20MARKET%20HYPOTHESIS%20MAC%20KINLAY%201997.pdf). This is the original paper, not a secondary claim about its author.

## Corrections and scope

The compound surname in `lopez2018` is now stored as `Lopez de Prado, Marcos` (with the original accent in BibTeX), preventing the incorrect parsing as initials "M. L. de Prado". The Ovadia entry contains all nine verified authors rather than a truncated literal author list. No invented reference, DOI or author email was added. Jacobs/Hoste and Huang et al. are financial-event-extraction references, not benchmark claims for Vietnamese extraction accuracy. The Gemma citation identifies the model family; it does not verify the checkpoint or successful inference provenance of an historical local run. Software/portal entries are data-access references, not evidence of price-adjustment conventions. Historical access dates are retained; this document records the separate November metadata check.
