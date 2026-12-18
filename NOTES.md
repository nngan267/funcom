# Replication log: LeClair et al. (ICSE'19), ast-attendgru

## Môi trường Kaggle (16/12/2026)
- GPU: 2x Tesla T4 15GB (dùng 1)
- Python 3.13.16 | TF 2.21.0 | Keras 3.13.2 | tf-keras 2.21.0 | numpy 2.1.3 | nltk 3.9.1
- Python 3.13 → không cài được TF 1.12 gốc → phải port code sang tf-keras
- Keras 3 đã bỏ CuDNNGRU, fit_generator → lý do code gốc không chạy
- numpy 2 không cho tạo mảng từ các mảng khác độ dài → sẽ lỗi trong predict.py

## Dữ liệu (17/12/2026)
- Nguồn: https://icse2018.s3.us-east-2.amazonaws.com/funcom.tar.gz (3.8GB nén, 23GB giải nén)
- Giải nén vào /tmp/funcom-data (không để trong /kaggle/working vì giới hạn 20GB)
- --data cho train/predict: /tmp/funcom-data/funcom/data/standard
  (dataset.pkl 2.2GB, dats.tok, coms.tok, smls.tok)
- --data cho bleu.py: /tmp/funcom-data/funcom/data/standard/output (chứa coms.test)
- output/ còn chứa dữ liệu dạng text thô (coms/dats/smls .train/.val/.test) và dataset.srcml
- data/sbt/: dataset cho baseline SBT; smls.tok là symlink hỏng → ../challengeset/smls.tok (không có trong file nén)

## Code trong file nén khác code GitHub
- File nén có thêm: predict_dual.py (ensemble attendgru + ast-attendgru, Section VIII), train_2.py, myutils_2.py
- Model chính: GitHub = models/ast_attendgru_xtra.py, file nén = models/ast_attendgru.py
- Kiến trúc giống nhau, chỉ khác tên biến
- MÂU THUẪN: bản GitHub ghi đè tdatlen = 50 ("ICSE'19 submission version"), paper viết 100

## Model đã train của tác giả
- standard/outdir/mdl-final-ast-attendgru.h5 (paper: 19.6 BLEU)
- challenge/outdir/xtra_E03_TA0.63_VA0.60.h5 (paper: 9.47 BLEU)
- Không có model attendgru → muốn tái tạo ensemble (20.9) phải tự train attendgru
- Không có file prediction sẵn

## Thông số đọc từ mdl-final-ast-attendgru.h5 (bằng h5py)
- code_len = 100 | ast_len = 100 | com_len = 13  → input code là 100, KHÔNG phải 50
- vocab: code 75000 | ast 75000 | comment 10908
- embedding: code 100 | ast 10 | comment 100
- 3x CuDNNGRU 256 units | TimeDistributed Dense 256 relu | Dense 10908 softmax
- optimizer: Adam mặc định (lr 0.001) | loss: categorical_crossentropy | metrics: accuracy
- keras_version: 2.3.1 (README ghi 2.2.4 → không khớp)
- Paper không nói optimizer/learning rate → lấy từ file .h5

## Tiến độ
- [x] Bước 0: GitHub fork + branch tf2-port, HF repo, Kaggle secrets
- [x] Bước 1: tf-keras 2.21 OK, GRU chạy trên GPU
- [ ] Bước 2: đang làm — đã tải data, xem cấu trúc, đọc model .h5
- [ ] Bước 3: port code sang TF2

## Thông số đọc từ challenge/outdir/xtra_E03_TA0.63_VA0.60.h5
- Kiến trúc giống standard: 3 input (100, 100, 13), embedding 100/10/100, 3x GRU 256
- vocab: code 50000 | ast 50000 | comment 44707 (standard: 75000/75000/10908)
- keras_version 2.1.6 | Adam lr 0.001 | categorical_crossentropy
- → train trên dataset/tokenizer KHÁC (có thể là thư mục challengeset, không có trong file nén)
- → có thể không đánh giá lại được bằng trọng số tác giả, cần kiểm tra vocab của các file .tok
- Câu hỏi mở: cổng code nhận số 0 (--zero-dats) hay nhận AST?

## PHÁT HIỆN QUAN TRỌNG: tokenizer trong data/standard (17/12/2026)
- vocab: code 50000 | comment 44707 | AST 50000
- → KHỚP model challenge (xtra_E03), KHÔNG khớp model standard (75000/10908/75000)
- → Có thể đánh giá lại model challenge (9.47 BLEU) bằng trọng số tác giả
- → KHÔNG đánh giá lại được model standard (19.6) bằng trọng số tác giả: thiếu tokenizer tương ứng
- → Thí nghiệm standard phải tự train; cần hỏi anh về nguồn dữ liệu khớp với model standard
- Lỗi "No module named tokenizer" dù file tồn tại → do cache import → thêm importlib.invalidate_caches()

## Kiểm tra dataset.pkl (data/standard), 17/12/2026
- Load 19 giây, RAM +5.1GB → đủ để train song song 2 model trên 2 GPU
- train 1,954,807 | val 104,273 | test 90,908 | tổng 2,149,988 (90.9/4.8/4.2%) → khớp paper
- Độ dài: comment 13 | code 100 | AST 100 → khớp paper
- dataset.pkl chứa sẵn tokenizer (comstok 44707, datstok 50000, smltok 50000) + config:
  {datvocabsize 50000, comvocabsize 44707, smlvocabsize 50000, datlen 100, comlen 13, smllen 100}
- Số lớn nhất trong dữ liệu = vocab - 1 cho cả 3 phần → dữ liệu và tokenizer khớp tuyệt đối
- Key code là dtrain/dval/dtest; config dùng datvocabsize → khớp CODE TRONG FILE NÉN, không phải code GitHub
- → Bước 3 sẽ port code trong file nén

## Tiến độ
- [x] Bước 2: dữ liệu đã kiểm tra xong (chưa upload HF)

## ✅ KẾT QUẢ: Tái hiện thí nghiệm challenge (RQ2), 17/12/2026
- Code: tarball/challenge, port sang TF2 (tf_keras, CuDNNGRU→GRU, init_tf, fix numpy2, load_model_from_weights)
- Trọng số: xtra_E03_TA0.63_VA0.60.h5 của tác giả (tf_keras tự chuyển trọng số CuDNNGRU → GRU)
- Dữ liệu: data/standard, ô code = toàn 0 (gendescr_3inp: np.zeros_like(dats))
- Test: 90,908 mẫu, greedy, batch 1000, T4, 861 giây
- BLEU: Ba 9.49 | B1 26.09 | B2 11.22 | B3 6.14 | B4 4.52
- Paper: Ba 9.47 | B1 25.7  | B2 11.0  | B3 6.1  | B4 4.7   → KHỚP
- Bài học: chạy thử 2000 mẫu đầu cho BLEU 2.72 vì chỉ thuộc vài project → không đại diện
- Prediction: HF nngan267/funcom-outputs/challenge/

## ✅ KẾT QUẢ: Standard experiment (RQ1), 18/12/2026
- Train lại 2 epoch (~4,75 giờ/epoch, 2x T4 song song), code tarball/standard đã port TF2
- Chọn epoch theo BLEU trên val: ast E01 19,94 → E02 20,62; att E01 19,89 → E02 20,36 → chọn E02
- Test (90.908 mẫu), greedy:
  - ast-attendgru E02: Ba 19,37 | B1 38,88 | B2 21,96 | B3 14,74 | B4 11,17 (paper 19,6 / 39,3 / 22,2 / 14,9 / 11,4)
  - attend-gru E02:    Ba 18,72 | B1 38,13 | B2 21,29 | B3 14,15 | B4 10,70 (paper 19,4 / 39,0 / 22,0 / 14,8 / 11,3)
- Khác paper: 2 epoch thay vì chọn trong 10 (paper: tốt nhất ở epoch 5–6)
- Lỗi gặp: chạy 2 predict song song + kernel notebook → hết RAM, kernel restart → chạy lần lượt
- Prediction: HF nngan267/funcom-outputs/standard/predictions/
