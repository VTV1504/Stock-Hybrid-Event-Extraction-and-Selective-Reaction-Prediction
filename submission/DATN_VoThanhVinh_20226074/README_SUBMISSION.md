# DATN Submission Package

## Thong tin do an

- Ten do an: LLM-Assisted Event-Based Stock Price Reaction Prediction for Vietnamese Corporate Actions
- Sinh vien: Vo Thanh Vinh
- MSSV: 20226074
- Giang vien huong dan: Assoc. Prof. Dr. Cao Tuan Dung

## Mo ta ngan

Day la do an dinh huong nghien cuu ve du doan phan ung gia co phieu theo su kien doanh nghiep tren thi truong chung khoan Viet Nam. He thong gom crawler tin CafeF, rule-based va LLM-assisted event extraction, validation, thu thap gia that tu vnstock va CafeF fallback, xay dung event windows, feature engineering, abnormal-return labeling, XGBoost va cac baseline, selective prediction, reaction analysis va cac bao cao thuc nghiem.

## Cau truc folder

- `report/`: bao cao PDF va source LaTeX.
- `ppt/`: slide thuyet trinh Beamer LaTeX va file PDF da bien dich.
- `source code/`: ma nguon pipeline va script tai lap.
- `lib/`: requirements va ghi chu phu thuoc.
- `data/Input/`: du lieu dau vao quan trong cho thuat toan va training.
- `data/Output/`: model, bang ket qua, prediction output, reports va thesis assets.
- `data/Experiment/`: file phuc vu doi chieu va tai lap thuc nghiem.
- `platform/`: thong tin moi truong chay.
- `video/`: video demo neu co.

## Cach chay nhanh nhat

Doc `source code/Note.txt` de cai moi truong va chay lai code. De tai lap ket qua ma khong crawl lai tin, khong goi LLM va khong crawl lai gia, su dung cac file cached trong `data/Input/` va chay cac script training/evaluation trong `source code/scripts/`.

## Doi chieu input/output/experiment

`data/Input/` chua du lieu validated events, event windows, gia that va dataset abnormal-return. `data/Output/` chua models, trong do `data/Output/models/baseline/` gom Logistic Regression, Random Forest va LightGBM baseline artifacts, con `data/Output/models/` gom cac XGBoost artifacts, final reports, tables, charts va thesis assets. `data/Experiment/EXPERIMENT_NOTE.txt` mo ta split, label, neutral zone va file doi chieu voi bang trong thesis.

Day la do an dinh huong nghien cuu, vi vay `data/Input`, `data/Output` va `data/Experiment` la cac thanh phan quan trong nhat de kiem tra va tai lap ket qua.
