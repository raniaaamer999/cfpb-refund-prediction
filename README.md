# Which Bank Complaints End With Money Back?

### Predicting monetary relief in CFPB banking complaints

**Data Bootcamp Final Project**
**Team:** Rania Aamer, Aleena Leghari, Zainab Aamer

---

## Repository guide

| Path | What it holds |
|---|---|
| `README.md` | This write up: introduction, data, methods, results and next steps |
| `src/get_data.py` | Code that downloads the complaints from the CFPB API |
| `src/helpers.py` | Shared helper functions (gain and lift at 20%, gain curve, refund rate tables) |
| `notebooks/01_EDA.ipynb` | Data checks, cleaning and exploratory analysis |
| `notebooks/02_Modeling.ipynb` | Model building, comparison and interpretation |
| `notebooks/03_Text_Embeddings.ipynb` | Adding the customers' written complaints: word counts, learned embeddings, BERT and FinBERT embeddings |
| `src/text_data.py` | Code that downloads the archived complaint text and turns it into BERT embeddings |
| `data/text/` | The 30,000 complaint sample used in notebook 03 and a small table of text coverage by year |
| `data/cfpb_clean.csv.gz` | The cleaned table (772,349 complaints) used by the modeling notebook |
| `figures/` | Every chart used in this write up |
| `app/streamlit_app.py` | A small Streamlit app that scores a new complaint with the final model |

**How to run it.** Clone the repository, open the `notebooks` folder and run `01_EDA.ipynb`, `02_Modeling.ipynb` and `03_Text_Embeddings.ipynb` from top to bottom (all three also run in Google Colab, see the first cell of each). The first notebook downloads the raw data from the API the first time it runs, which takes about 10 minutes. The raw file is about 230 MB, too large for GitHub, so it is not stored in the repository. Notebook 03 downloads the two pretrained models from Hugging Face and computes the BERT embeddings the first time it runs (about one hour on a laptop CPU, a few minutes on a Colab GPU). The embeddings (about 90 MB each) are too large for GitHub, so they are saved locally in `data/text` and reused after that. The app runs with `streamlit run app/streamlit_app.py` after the modeling notebook has saved the model.

**Libraries:** pandas, numpy, matplotlib, seaborn, requests, scikit-learn, xgboost, torch, streamlit, transformers (BERT and FinBERT) and tensorflow (only for its text `Tokenizer`).

---

## 1. Introduction

### The problem

When a customer has a problem with a bank, a credit card, a prepaid card or a money transfer app, they can file a complaint with the Consumer Financial Protection Bureau (CFPB), the US agency that oversees consumer finance. The CFPB sends the complaint to the company, which must respond. Most complaints are closed with an explanation. About one in eight ends with the company giving the customer money back: a refund, a reversed fee or a credited charge. The CFPB records this as *"Closed with monetary relief"*.

### User story

> **As** the head of a bank's complaint response team,
> **I want** to know, on the day a complaint arrives, how likely it is to end with money back to the customer,
> **so that** my team can review the most likely refund cases first, fix real errors faster and see which products and issues keep costing us money.

Our team can give extra attention to about one in five complaints. So the question that matters most to this user is: *if we review the top 20% of complaints first, how many of the real refund cases do we catch?*

### Predictive task

For each banking complaint, predict whether it will be closed with monetary relief (1) or not (0), using only information available on the day it is filed: the product, sub product, issue, sub issue, company, state, how it was sent, the customer tags (older American, servicemember) and the date.

### Summary of findings

1. The outcome is predictable from the moment a complaint arrives. Our best model, XGBoost, reaches a **ROC AUC of 0.825** on 2024 complaints it never saw during training.
2. Reviewing the top 20% of complaints by the model's score finds 56% of all refunds, 2.8 times more than reviewing a random 20%. That is a lift of **2.8 at 20%**.
3. Accuracy is misleading here. Because only about 13% of complaints end with money back, a model that always says "no" is already 86% accurate. Every model we built lands between 86.1% and 86.5% accuracy, while their lift ranges from 2.6 to 2.8. We therefore compare models by ranking quality.
4. Most of the signal is simple. The issue (fees, wrong charges and disputed purchases lead to refunds), the product (prepaid and credit cards more than money transfers) and the company explain most of the outcome. Plain logistic regression comes within 1% of XGBoost.
5. On 2025 data the ranking held up and improved (AUC 0.846, lift 3.1), but the model expected more refunds than really happened, because the refund rate fell sharply in 2025. The cutoff for "review first" should be reset from recent data.
6. The customers' written stories add only a little. Following our professor's suggestion, we turned the complaint text into embeddings, including the financial pretrained model FinBERT. Text alone finds refunds well above random (lift up to 2.4) but below the form fields (2.65 on the same complaints). Adding text to the form fields raised lift at 20% only from 2.65 to 2.73, and not consistently, because the text mostly repeats the company and issue the customer already picked on the form. FinBERT did no better than general BERT or plain word counts.

---

## 2. Data Description

### Source

The [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/), a free public database of complaints about consumer financial products. We downloaded it through its public API with `requests`, one month at a time, using `src/get_data.py`.

**Scope:** all complaints received from January 1, 2020 to December 31, 2025 about five banking products: checking or savings accounts, credit cards, prepaid cards, money transfer services and the older combined label "credit card or prepaid card". This gave 772,936 complaints.

**Unit of observation:** one complaint, filed by one customer about one company.

**Complaint text.** Each complaint can also include the customer's written story (the *narrative*). The CFPB stopped publishing these in August 2026, so our API download has none. For notebook 03 we used a public archived copy of the database on Hugging Face (`davidheineman/consumer-finance-complaints-large`, complaints up to January 2025) and joined only its text to our data on `complaint_id`, keeping our own labels. About half of the 2020 to 2024 banking complaints have text and none from 2025 do.

### Important variables

| Variable | Meaning | Example |
|---|---|---|
| `company_response_to_consumer` | How the company closed the complaint, the source of our target | Closed with monetary relief |
| `product`, `sub_product` | What the complaint is about | Credit card, General purpose credit card |
| `issue`, `sub_issue` | The customer's problem, chosen from the CFPB form | Fees or interest |
| `company` | The company the complaint is about (1,648 companies) | JPMORGAN CHASE & CO. |
| `state` | The customer's state | NY |
| `submitted_via` | How the complaint arrived | Web, Referral, Phone |
| `tags` | Older American or servicemember | Older American |
| `date_received` | When the CFPB received the complaint | 2024-03-05 |

**Target:** `refund` = 1 if the complaint was *Closed with monetary relief*, 0 if it was closed with an explanation or with non monetary relief.

### Why this question matters

For banks, complaints that end in a refund are the ones that cost money and often point to a real error in a product or process. Spotting them early lets a team fix the cause sooner. For regulators and consumer advocates, knowing which complaints tend to get money back shows where customers are most often harmed.

### Data preparation (details in `01_EDA.ipynb`, section 3)

All 15 columns came in as text, so we converted the two date columns to dates and checked that the range is exactly 2020 to 2025. There were no duplicate complaints. We removed 587 complaints that had no final outcome yet (untimely or still in progress), since they cannot be labeled. For missing values, a blank `tags` meant no tag rather than unknown, so we turned it into two yes/no columns. Missing `sub_issue` (20%) became "Not given", because many issues on the CFPB form simply have no sub issue, and missing `state` (2%) became "Unknown" so we could keep those rows.

We dropped three columns, `company_public_response`, `timely_response` and `date_sent_to_company`, because they are only filled in after the company responds and would leak the answer into the model. We also fixed the 2023 product label change (the CFPB split "Credit card or prepaid card" into two labels) by mapping the old label with the sub product. Most ZIP codes are masked for privacy, so we kept only a "ZIP fully hidden" flag and used state for location. Very rare values, like the 10 email complaints and territories, stay in the data; the encoder groups rare categories in the model.

**Result:** a clean table of 772,349 complaints with no missing values and only information known on the day of filing.

---

## 3. Exploratory Data Analysis (details in `01_EDA.ipynb`, sections 4 and 5)

About 12.8% of banking complaints end with money back, so the target is imbalanced.

**The product matters.** Prepaid card complaints get money back almost four times as often as money transfer complaints, even though money transfer has about seven times as many complaints.

![Refund rate by product](figures/01_refund_rate_by_product.png)

**The issue matters even more.** Complaints about fees or interest end with money back 35% of the time and disputed purchases on a statement 29%, while complaints about getting a credit card or about credit reports almost never do (under 2%). The fix for the first group is usually a payment; for the second it is an explanation or a correction.

**The company matters a lot.** Among companies with at least 5,000 complaints, refund rates range from 0% to about 35%. Credit bureaus and payment networks (Equifax, Experian, TransUnion, Block, Early Warning) sit near zero because they rarely hold the customer's money.

![Refund rate by company](figures/02_refund_rate_by_company.png)

**Grouping companies with KMeans.** We described the 58 companies with at least 1,000 complaints by their product mix, refund rate and size, and grouped them with KMeans (k = 4, best silhouette of 0.39). The groups split by product focus (checking and savings banks, card issuers, money transfer apps and prepaid card firms), but their average refund rates are close (8% to 13%) while refund rates inside every group range from near 0% to over 27%. So what a company sells explains only part of the company differences, and the model needs the company as its own input.

**The refund rate fell over time.** Complaints quadrupled from 2020 to 2025, while the refund rate fell from about 16% to 8.8% in 2025. The drop shows up in every product and is sharpest for money transfers, whose complaints also jumped five times in 2025.

![Volume and refund rate by year](figures/03_volume_and_refund_rate_by_year.png)

**Smaller signals:** referred complaints (17%) and complaints from older Americans (19%) get money back more often than average.

**What this meant for modeling:** use issue, product and company as the core inputs, score models by ranking quality rather than accuracy and split the data by time because the refund rate shifts from year to year.

---

## 4. Models and Methods (details in `02_Modeling.ipynb`)

### Train and test split by time

A random split would let a model learn from 2024 and be tested on 2023, which no real team could do. Because the refund rate also changes over time, a random split would overstate performance. We split by date instead:

| Set | Years | Complaints | Refund rate | Use |
|---|---|---|---|---|
| Train | 2020 to 2023 | 355,542 (random sample of 150,000 used to fit) | 15.4% | Fit and tune |
| Test | 2024 | 151,778 | 13.9% | Compare models and choose one |
| Future check | 2025 | 265,029 | 8.8% | Final test of the chosen model |

### Preprocessing

All categories are one hot encoded with `OneHotEncoder` inside `make_column_transformer`, giving 357 input columns. Categories with fewer than 50 training complaints are grouped into an "infrequent" column, and companies that first appear after 2023 are treated the same way. Every model uses the same preprocessing inside a `Pipeline`.

### Models

| Model | Setup |
|---|---|
| Baseline | `DummyClassifier`: gives every complaint the training refund rate |
| K nearest neighbors | Fit on 30,000 complaints; k = 25, 75 and 150 compared, 150 kept |
| Logistic regression | All 150,000 training complaints |
| Decision tree | Entropy criterion; depth and minimum leaf size chosen by `GridSearchCV` with 3 fold cross validation |
| Random forest | 200 trees, minimum 5 complaints per leaf |
| XGBoost | 400 trees; depth and learning rate chosen by `GridSearchCV` (best: depth 6, rate 0.1) |
| Neural network | PyTorch: 357 inputs, hidden layers of 64 and 32 with ReLU, sigmoid output, `BCELoss`, `Adam`, 8 epochs in mini batches of 512 |

### Text models (details in `03_Text_Embeddings.ipynb`)

BERT embeddings are slow without a GPU, so the text models use a random sample of 20,000 complaints with text from 2020 to 2023 for training and 10,000 from 2024 for testing, keeping the same time split. To measure what text adds, we refit the form field models on exactly the same sample first.

| Text input | Setup |
|---|---|
| Word counts | `Tokenizer(num_words=1000)` and `texts_to_matrix`, then logistic regression |
| Learned embedding | `texts_to_sequences`, `pad_sequences(maxlen=200)`, `nn.Embedding` with 64 numbers per word, then either average pooling or a bidirectional `nn.LSTM`, trained with `BCELoss` and `Adam` |
| Pretrained embedding | `AutoTokenizer` and `AutoModel` for `bert-base-uncased` and the financial model `ProsusAI/finbert`, no fine tuning, first 128 word pieces, [CLS] vector or mean pooling, then `StandardScaler` and logistic regression |
| Form fields plus text | One hot form fields placed next to word counts, BERT or FinBERT columns, then XGBoost |

### Evaluation

* Gain and lift at 20% are our main scores because they answer the user story directly. We use the same `gain_lift_at_fraction` function as the Churn Prediction Cup.
* ROC AUC measures ranking quality across all thresholds.
* Accuracy is reported to show why it is not enough on its own.
* Train versus test AUC checks for overfitting.

---

## 5. Results and Interpretation

### Model comparison on 2024

| Model | Train AUC | Test AUC | Test accuracy | Gain at 20% | Lift at 20% |
|---|---|---|---|---|---|
| XGBoost | 0.814 | 0.825 | 0.865 | 0.562 | 2.81 |
| Random forest | 0.843 | 0.822 | 0.863 | 0.556 | 2.78 |
| Logistic regression | 0.787 | 0.818 | 0.862 | 0.554 | 2.77 |
| Neural network | 0.824 | 0.819 | 0.863 | 0.542 | 2.71 |
| Decision tree | 0.801 | 0.803 | 0.862 | 0.532 | 2.66 |
| KNN (k = 150) | 0.758 | 0.790 | 0.861 | 0.512 | 2.56 |
| Baseline | 0.500 | 0.500 | 0.861 | 0.201 | 1.00 |

![Cumulative gain on 2024](figures/04_cumulative_gain_2024.png)

**What the results show:**

* Every model clearly beats the baseline. Random checking of 20% of complaints finds 20% of refunds; our models find 51% to 56%.
* Accuracy hides these differences. All models sit within half a percentage point of the baseline's 86.1% accuracy, because at the default 0.50 threshold they rarely predict a refund. Lift separates them clearly.

![Accuracy against lift](figures/05_accuracy_vs_lift.png)

* XGBoost is best on both AUC and lift, but the top four models are close. Most of the signal is in a few clear patterns that even logistic regression captures.
* No sign of overfitting. Train and test AUC are close for every model. Test AUC is slightly higher than train AUC for most models because 2024 has more credit card complaints, which turn out to be the easiest product to rank (credit card AUC 0.86 against 0.75 for checking and savings).

### Choosing a decision threshold

At the default 0.50 cutoff the model flags only 2% of complaints and catches only 9% of refunds, which is far too few for the user story. Going the other way, a cutoff of 0.10 would flag half of all complaints. A cutoff of 0.24 flags exactly the top 20% of 2024 complaints, and at that point 39% of flagged complaints are real refunds and we catch 56% of all refunds.

At 0.24 the team would have reviewed about 30,400 complaints first in 2024, of which about 11,900 ended in a refund (39%, against 13.9% for a random complaint). The roughly 9,200 refunds below the cutoff still go through the normal process; they are just not fast tracked.

![Confusion matrix](figures/06_confusion_matrix_top20.png)

### What the model learned

* The scores behave like real probabilities. When complaints are split into ten equal groups by score, the predicted and actual refund rates match closely in every group. The top 10% had a 47% refund rate; the bottom 30% had under 2%.
* The issue matters most. Logistic regression weights and a shallow decision tree agree that a wrong amount charged, a disputed purchase on a statement and fees or interest raise the chance of a refund the most, while mobile wallet account problems, credit report use, problems adding money and getting a credit card lower it the most.
* The company matters next. The first rule in the shallow tree is whether the company is Bank of America, whose complaints ended with money back about 30% of the time in the training years, roughly double the average.

![Shallow tree rules](figures/07_shallow_tree_rules.png)

* The model is stronger for cards than for accounts and transfers (AUC about 0.86 for credit and prepaid cards, 0.75 to 0.77 for checking, savings and money transfer). Account and transfer problems vary more, and we expected the details that decide them to be in the customer's written story. Notebook 03 tested this: adding the text helped checking and savings a little (lift 2.32 to 2.39) but not money transfers.

### Future check on 2025

| | 2024 test | 2025 future |
|---|---|---|
| ROC AUC | 0.825 | 0.846 |
| Gain at 20% | 0.562 | 0.610 |
| Lift at 20% | 2.81 | 3.05 |
| Actual refund rate | 13.9% | 8.8% |
| Average predicted probability | 13.4% | 10.7% |

The model's ranking held up and even improved in a year it never saw. Its probability level did not: it expected 10.7% refunds but only 8.8% happened. So the team can trust the order of the scores but should set the "review first" cutoff from recent data rather than a fixed number.

### Does the complaint text help? (notebook 03)

Results on 10,000 complaints with text from 2024 (about 1,590 refunds):

| Model | Test AUC | Gain at 20% | Lift at 20% |
|---|---|---|---|
| Form fields + word counts, XGBoost | 0.820 | 0.546 | 2.73 |
| Form fields + FinBERT mean, XGBoost | 0.804 | 0.546 | 2.73 |
| Form fields only, XGBoost | 0.804 | 0.530 | 2.65 |
| Form fields + BERT mean, XGBoost | 0.803 | 0.527 | 2.63 |
| Text only, learned embedding (average) | 0.768 | 0.480 | 2.40 |
| Text only, word counts | 0.763 | 0.466 | 2.33 |
| Text only, BERT mean | 0.742 | 0.443 | 2.22 |
| Text only, FinBERT mean | 0.737 | 0.439 | 2.19 |
| Text only, FinBERT [CLS] | 0.710 | 0.395 | 1.98 |
| Text only, learned embedding (LSTM) | 0.688 | 0.354 | 1.77 |

![Lift of the text models](figures/09_text_model_lift.png)

* The text carries real signal, but less than the form fields. The best text only model finds 48% of refunds in the top 20% without knowing the product, issue or company.
* Adding text gives a small gain that is not reliable. The best combined models find about 25 more refunds per 10,000 complaints than the form fields alone. When we split the test complaints into five random groups, they won in only 3 of the 5, so the gain is within normal chance variation.
* Why so little? The words that predict refunds best are mostly company names (Bank of America, Coinbase, Comenity, Amex) and issue words (fees, interest, compromised), which the form fields already contain.

![Words linked to refunds](figures/08_text_words.png)

* Financial pretraining did not help here. Used without fine tuning, FinBERT scored about the same as general BERT and below plain word counts and a small embedding learned from our own complaints. FinBERT was trained on financial news and tuned to detect positive or negative tone, but nearly every complaint is negative, so that knowledge does not separate refund cases. Mean pooling beat the [CLS] vector for both pretrained models.
* Our recommendation stays the form field XGBoost model. It works for every complaint, including the half with no written story and all of 2025, and it is simpler to explain.

### Careful with "why"

All findings describe patterns, not causes. A higher refund rate for a company does not prove it treats customers more fairly. It could also come from the products it sells, the kinds of customers who complain about it or how it reports outcomes to the CFPB. Likewise, the drop in refunds in 2025 lines up with the jump in money transfer complaints, but our data cannot tell us whether that is the cause or whether companies, customers or the CFPB itself changed.

---

## 6. Conclusion and Next Steps

### Conclusion

We were honestly surprised that plain logistic regression came within 1% of XGBoost. It made us trust the simple story more: the issue, the product and the company do most of the work.

We can predict, on the day a banking complaint is filed, whether it will end with money back well enough to be useful. Our best model, XGBoost, finds 56% of all refund cases in the top 20% of complaints, 2.8 times better than random, and it kept its ranking power on 2025 data. The main drivers are easy to explain: the issue, the product and the company. Adding the customers' written stories as embeddings, including the financial model FinBERT, improved the ranking only slightly and not consistently, because the text mostly repeats what the form already records. For a complaint team, that means a simple scoring step could send more than half of the likely refund cases to the front of the queue while reviewing only one in five complaints.

### Limitations

1. Text only for part of the data. The CFPB stopped publishing the customers' written stories in August 2026. Our text comes from a third party archived copy, covers only about half of the 2020 to 2024 complaints (those whose customers agreed to publish it) and has nothing for 2025, so the text models could not be checked on the 2025 shift. Complaints with text also get refunds slightly more often (15.6% against 12.5% in 2024). For speed, the text models used 20,000 training complaints and only the first 128 word pieces of each story.
2. The company reports the outcome. "Closed with monetary relief" is how the company describes its own response. We cannot see how much money was returned, and companies may label similar outcomes differently.
3. Only complaints that reach the CFPB. Many customers complain to the bank directly. Our data shows the cases customers escalated, which may differ from all complaints a bank receives.
4. The world changes. The refund rate fell sharply in 2025. A model trained on older years overestimates how often refunds happen, so it needs regular refitting and a cutoff based on recent data.
5. Sampling for speed. We fitted the models on 150,000 of the 355,542 training complaints (and KNN on 30,000). Refitting XGBoost on all training complaints moved the 2024 AUC only from 0.825 to 0.827, so the effect is small.

### Next steps

If we had more time, the first thing we would try is the monthly refit below, because the 2025 drop showed us how quickly a fixed model goes out of date.

1. Recalibrate monthly. The most useful next step is to test a rolling setup: refit the model each month on the last 24 months and set the "review first" cutoff as the top 20% of the previous month's scores. We would measure whether this keeps lift at 20% above 2.8 through 2025 while fixing the overestimate.
2. Add company history as a feature. For each complaint, add the company's refund rate over the previous 12 months. This would capture changes in a company's behavior over time, which one fixed company column cannot.
3. Fine tune FinBERT on our label. We used BERT and FinBERT only as fixed embedding makers. The next text step is to fine tune FinBERT on the refund label with the Hugging Face `Trainer` in Colab on a GPU, using all 255,500 complaints with text and the first 512 word pieces, and add its predicted probability as one column next to the form fields. We would keep it only if it raises lift at 20% above 2.73 in all five random test groups.

---

## Methods used from class

| Class | Topic | Where we used it |
|---|---|---|
| 3 to 5 | pandas, selection, filtering, groupby, missing values | EDA sections 3 and 4 |
| 6 and 7 | seaborn, exploratory data analysis | All charts |
| 8 and 9 | Accessing data with APIs | `src/get_data.py` |
| 13 | Pipelines, `make_column_transformer`, `OneHotEncoder` | Modeling section 3 |
| 14 and extras | Model complexity, `GridSearchCV`, cross validation | Decision tree and XGBoost tuning |
| 16 | Baseline, K nearest neighbors | Modeling sections 5 and 6 |
| 17 and 18 | Logistic regression, decision thresholds | Modeling sections 7 and 12 |
| 19 | Decision trees, entropy, cumulative gain and lift | Modeling sections 8, 11 and 13 |
| 20 | Random forest, XGBoost, lift at 20% | Modeling sections 9 and 11 |
| 21 | KMeans, silhouette | EDA section 5 |
| 22 | pickle, Streamlit | `app/streamlit_app.py` |
| 23 | PyTorch neural network | Modeling section 10, text notebook section 4b |
| 24 | Text classification: `Tokenizer`, `texts_to_matrix`, `pad_sequences`, RNN and LSTM | Text notebook sections 4a and 4b |
| 25 | Embeddings (`nn.Embedding`), pretrained embeddings with `AutoModel` | Text notebook sections 4b and 4c |
| Hugging Face class | Pretrained BERT models with `AutoTokenizer` and `AutoModel` | Text notebook section 4c (BERT and FinBERT) |
