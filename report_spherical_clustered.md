# Báo cáo phương pháp Clustered FedAVG

## Danh mục ký hiệu toán học

| Ký hiệu | Ý nghĩa |
|---|---|
| $M$ | Tổng số client tham gia ($M = 25$) |
| $d$ | Số tham số mô hình (CNN: 117,866) |
| $n_i$ | Số mẫu huấn luyện của client $i$ |
| $N$ | Tổng số mẫu toàn hệ thống ($\sum_{i=1}^{M} n_i$) |
| $\theta^t$ | Trọng số global model ở   đầu vòng $t$ |
| $\theta_i^{t+1}$ | Trọng số local model của client $i$ sau vòng $t$ |
| $\Delta \theta_i^t$ | Model update của client $i$ ($\theta_i^{t+1} - \theta^t$) |
| $K$ | Số cụm khi cluster các client |
| $C_k$ | Tập client thuộc cụm thứ $k$ |
| $N_k$ | Tổng số mẫu trong cụm $C_k$ ($\sum_{i \in C_k} n_i$) |
| $\bar{\Delta}_k$ | Model update trung bình của cụm $C_k$ |
| $\Delta \theta_{\text{global}}$ | Model update tổng hợp trên server |
| $\alpha$ | Tham số phân phối Dirichlet ($\alpha = 0.1$) |
| $E, B, \eta$ | Số epoch ($3$), batch size ($64$), lr ($0.01$) |

## 1. Kịch bản dữ liệu và phương pháp

Trong bài toán **Non-IID + Global Long-Tail Imbalance**, các lớp thiểu số chỉ chiếm tỷ trọng rất nhỏ trong tổng dữ liệu nên bị cập nhật của lớp đa số lấn át khi dùng FedAvg. Phương pháp sử dụng kịch bản dữ liệu như sau:

![Phân bố toàn bộ tập train CIFAR-10 Global Imbalance 20:1](./report_assets/fig_global_cifar10_imb.png)

Phương pháp giữ nguyên local SGD trên edge device và thay aggregation phía server bằng phân cụm theo cosine similarity, tổng hợp công bằng giữa các cụm. Edge device chỉ gửi model update $\Delta \theta_i^t = \theta_i^{t+1} - \theta^t$ và số mẫu $n_i$.

**Pha 1 — Warm-up & Chốt cụm (các vòng đầu):**

```mermaid
flowchart TD
    subgraph Edge1["Edge Devices"]
        direction LR
        G1["Global model (Round t-1)"] --> SGD1["Local train (SGD)"] --> Up1["Upload (Δθ_i, n_i)"]
    end

    subgraph Server1["Server (Warm-up & Aggregation)"]
        direction LR
        Cls["Phân cụm cosine (classifier layer)"]
        Cls --> Hist["Lưu lịch sử cụm"] -. "Hết warm-up" .-> Lock["Chốt cố định K cụm"]
        Cls --> L1a["Tính trung bình mỗi cụm"] --> L2a["Server: cộng đều 1 / K trung bình của các cụm"] --> Out1["Global model (Round t)"]
    end

    Edge1 --> Server1
```

**Pha 2 — Huấn luyện sau Warm-up (các vòng còn lại):**

```mermaid
flowchart TD
    subgraph Edge2["Edge Devices (25 clients)"]
        direction LR
        G2["Global model (Round t-1)"] --> SGD2["Local train (SGD)"] --> Up2["Upload (Δθ_i, n_i)"]
    end

    subgraph Server2["Server (Locked-Cluster Aggregation)"]
        direction LR
        Fix["Dùng lại K cụm đã chốt"] --> L1b["Tính trung bình mỗi cụm"] --> L2b["Server: cộng đều 1 / K trung bình của các cụm"] --> Out2["Global model (Round t)"]
    end

    Edge2 --> Server2
```

1. **Warm-up & Phân cụm bằng cosine:** Train warm-up các vòng đầu; ở mỗi vòng warm-up, server lấy model update (hiện chỉ lấy trọng số lớp classifier) và phân cụm client bằng **cosine similarity** (Spherical K-Means + Elbow để tự chọn số cụm $K$). Hết warm-up, server tổng hợp kết quả các vòng đầu để chốt $K$ cụm cố định và dùng lại cho các vòng sau.
2. **Tổng hợp 2 tầng (Weighted trong cụm + Equal trên server):**
   - **Trong cụm $C_k$** ($N_k = \sum_{i \in C_k} n_i$): $\bar{\Delta}_k = \sum_{i \in C_k} \frac{n_i}{N_k}\,\Delta \theta_i$
   - **Trên server ($K$ cụm):** $\Delta \theta_{\text{global}} = \frac{1}{K}\sum_{k=1}^{K} \bar{\Delta}_k \implies$ trọng số hiệu dụng của client $i \in C_k$ là $\frac{1}{K}\cdot\frac{n_i}{N_k}$.

## 2. Thực nghiệm

### 2.1. Experimental Setup

Thí nghiệm cố định cùng seed, dùng cùng 1 thuật toán train ở edge device, chung 1 mô hình khởi tạo để so sánh **3 cấu hình**:
1. **IID Baseline (FedAvg):** Dữ liệu chia đều cho 25 edge device (mỗi client vẫn mang tỷ lệ mất cân bằng toàn cục).

![Phân bố dữ liệu IID trên 25 clients CIFAR-10 Global Imbalance](./report_assets/fig_data_dist_25_iid.png)

2. **Non-IID FedAvg:** Dữ liệu lệch lớp cực đoan (Dirichlet $\alpha = 0.1$) tổng hợp bằng FedAvg chuẩn.
3. **Clustered FedAvg (Weighted + Equal $1/K$):** Phía server phân cụm client theo **cosine similarity của model update**, sau đó tính **model update trung bình** của từng cụm, rồi **cộng đều $1/K$ giữa các cụm** để cập nhật global model.

![Phân bố dữ liệu Non-IID Dirichlet alpha=0.1 trên 25 clients CIFAR-10 Global Imbalance](./report_assets/fig_data_dist_25_global.png)

- **Thiết lập chính:** **25 clients**, full participation ($100\%$ mỗi vòng), local SGD ($E = 3$, $B = 64$, $\eta = 0.01$), **200 rounds** (warm-up 40 rounds). Server có 1 tập data test cân bằng (IID).
- **Kiến trúc CNN** (117,866 params, không dùng BatchNorm/Dropout):
  - `Conv2d(3 → 16, kernel=5×5) → ReLU → MaxPool2d(2)`
  - `Conv2d(16 → 32, kernel=5×5) → ReLU → MaxPool2d(2)`
  - `Flatten (800) → Linear(800 → 128) → ReLU → Linear(128 → 10)`

### 2.2. Kết quả phân cụm sau warm-up

Sau 40 vòng warm-up, server chốt cố định **$K = 6$ cụm** trên 25 clients và giữ nguyên cấu trúc cụm từ Round 41 đến Round 200:

![Phân bố 6 cụm sau warm-up](./report_assets/fig_clusters_6_dist.png)

![Phân bố 25 clients theo 6 cụm](./report_assets/fig_clusters_25_grouped.png)

- **Tính chất của từng cụm:** Phần lớn client có cùng lớp chủ đạo được gom chung cụm:
  - **Cụm 1** (21.8%): Tập trung mạnh vào **C2 (77%)**, kèm một phần lớp thiểu số C5 (18%).
  - **Cụm 2** (36.2%): Gom nhóm lớp đa số **C1 (55%)** và **C0 (16%)** (kèm C4 từ Client 13).
  - **Cụm 3** (5.8%): Cụm nhỏ gom các client ít mẫu, chủ yếu gồm **C7 (36%)** và **C4 (35%)**.
  - **Cụm 4** (21.0%): Gồm 4 client nhỏ giàu **C6, C5, C9** ghép chung với Client 18 có lượng mẫu C0 rất lớn, nên tổng thể chiếm nhiều nhất là **C0 (63%)** và **C6 (21%)**.
  - **Cụm 5** (12.4%): Cụm thuần lớp nhất, tập trung gần như hoàn toàn vào **C3 (93%)**.
  - **Cụm 6** (2.8%): Cụm nhỏ nhất, tập trung vào **C5 (49%)**, **C4 (28%)** và một phần **C9 (7%)**.

- **Hiện tượng ghép lẫn cụm:** Vì số cụm chốt được ($K = 6$) ít hơn 10 lớp và việc phân cụm dựa trên hướng cập nhật ở các vòng đầu (khi CNN chưa hội tụ ổn định), một vài client có thể bị kéo sang cụm khác do ảnh hưởng của **lớp phụ** thay vì lớp chiếm nhiều mẫu nhất:
  - **Client 13** (chủ yếu C4) có thêm 11.6% mẫu C1 nên bị kéo vào **Cụm 2** (cụm C1/C0).
  - **Client 18** (91.8% C0) không có mẫu C1 để ghép vào Cụm 2, nhưng lại có 215 mẫu C6 nên bị kéo vào **Cụm 4** (nhóm các client giàu C6).

### 2.3. Kết quả thực nghiệm


![So sánh Test Accuracy và Test Loss qua 200 rounds](./report_assets/fig_results_25_global.png)

- **Test Accuracy:** Trong giai đoạn warm-up 40 vòng đầu và đến khoảng Round 60, Clustered FedAvg có độ chính xác thấp hơn hoặc bám sát Non-IID FedAvg (39.43% so với 41.06% tại Round 40). Từ khoảng Round 120 trở đi, Clustered FedAvg vượt lên trên Non-IID FedAvg và kết thúc ở **50.80%** tại Round 200 (+1.93% so với Non-IID FedAvg **48.87%**, và -3.68% so với IID Baseline **54.48%**).
- **Test Loss:** Cả ba cấu hình đều đạt giá trị loss thấp nhất trong khoảng Round 128–164 (IID: 1.4521 @R128; Non-IID FedAvg: 1.6343 @R128; Clustered FedAvg: 1.4521 @R164), sau đó tăng trở lại về cuối quá trình huấn luyện. Tại Round 200, Test Loss của Clustered FedAvg ở mức **1.4959**, thấp hơn IID Baseline (**1.6389**) và Non-IID FedAvg (**1.8842**).

### 2.4. Kết quả theo nhóm lớp (Imbalanced Metrics, Round 200)

| Method | Overall<br>Acc | Macro-F1 | G-Mean | Minority<br>Recall<br>(C5–C9) | Majority<br>Recall<br>(C0–C4) | Class 9<br>Recall<br>(data ít nhất) |
|---|---:|---:|---:|---:|---:|---:|
| IID FedAvg | **54.48%** | **52.99%** | **49.81%** | 40.64% | **68.32%** | 15.4% |
| Non-IID FedAvg | 48.87% | 46.48% | 41.50% | 40.08% | 57.66% | 6.5% |
| Clustered FedAvg | 50.80% | 50.50% | 48.89% | **46.56%** | 55.04% | *26.6%* |

![Recall theo lớp và Imbalanced Metrics trên CIFAR-10 Global Imbalance CNN](./report_assets/fig_recall_25_cnn.png)

- **Đánh đổi giữa nhóm đa số và thiểu số:** Với FedAvg (kể cả IID), trọng số vẫn tỷ lệ theo số mẫu $n_i / N$ nên cập nhật bị chi phối bởi nhóm C0–C4 (chiếm 81.8% tập train), dẫn tới nhóm lớp hiếm — đặc biệt Class 9 — gần như bị bỏ qua. Khi Clustered FedAvg gom các client giàu lớp thiểu số vào cụm riêng và cộng đều $1/K$ trên server, đóng góp của cụm đa số bị nén bớt (làm giảm nhẹ recall ở C0–C2) để nhường tín hiệu học cho các lớp thiểu số, nhờ đó Minority Recall cao hơn cả IID FedAvg.
- **Ý nghĩa chênh lệch giữa Overall Acc, Macro-F1 và G-Mean:** **G-Mean** là trung bình nhân của Recall cả 10 lớp nên chỉ cần một lớp tụt thấp là chỉ số này bị kéo xuống mạnh — ở Non-IID FedAvg, G-Mean thấp hơn hẳn Overall Acc chính vì mô hình gần như không nhận diện được Class 9. Với Clustered FedAvg, cả ba chỉ số Overall Acc, Macro-F1 và G-Mean nằm khá sát nhau, cho thấy mô hình phân loại đều hơn giữa các lớp và ít đoán lệch về phía lớp đa số (Macro-F1 sát Overall Acc).

## 3. Phân tích chi phí

| Tiêu chí | FedAvg | Clustered FedAvg | Nhận xét |
|---|---|---|---|
| **Băng thông** | Truyền model update $\Delta \theta_i$ và $n_i$ lên server, nhận global model $\theta$ xuống | Giống FedAvg | Giữ nguyên băng thông mỗi vòng |
| **Chi phí tính toán cục bộ** | Chạy local SGD thuần trên edge device | Giống FedAvg | Không làm tăng chi phí tính toán hay bộ nhớ phía edge device |
| **Chi phí tính toán tại server** | Cộng trung bình có trọng số $O(Md)$ | Thêm Spherical K-Means + Elbow ($k=2..15$) trên lớp classifier trong 40 vòng warm-up; từ Round 41 chỉ cộng 2 tầng ($O(Md)$) | Phát sinh thêm chi phí phân cụm ở server nhưng nhẹ và chỉ tốn trong pha warm-up |
| **Siêu tham số** | Không có siêu tham số phân cụm | Thêm số vòng warm-up (40) và khoảng $k$ ($2..15$) | Cần tinh chỉnh thời gian warm-up; dễ ghép lẫn cụm nếu chốt sớm khi trọng số còn nhiễu |
| **Quyền riêng tư** | Dùng được Secure Aggregation (server chỉ đọc tổng mã hóa) | Server cần đọc riêng từng $\Delta \theta_i$ để phân cụm và tổng hợp theo cụm | Không dùng được SecAgg như FedAVG |
| **Hội tụ và hiệu năng** | Hội tụ nhanh đầu kỳ, Majority Recall cao (57.66%), nhưng Minority Recall (40.08%), G-Mean (41.50%) và Acc (48.87%) thấp | Chậm hơn và Accuracy thấp hơn,nhưng Minority Recall cao hơn (46.56%), G-Mean (48.89%) tương đương FedAVG| Đánh đổi nhẹ tốc độ đầu kỳ và Majority Recall để cải thiện Minority Recall; Acc vẫn thấp hơn IID (-3.68%) |
| **Phạm vi áp dụng** | Trọng số $n_i / N$ phù hợp dữ liệu cân bằng lớp, dễ bị lớp đa số chi phối khi lệch lớp | Cộng đều $1/K$ giữa các cụm giúp nâng trọng số cụm chứa lớp thiểu số | Phụ thuộc giả định dữ liệu bị lệch lớp; trên dữ liệu cân bằng lớp, cộng đều $1/K$ không có lợi thế |

