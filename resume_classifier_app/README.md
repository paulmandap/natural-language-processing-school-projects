# Resume Classifier App

An NLP-based application that automates resume screening using **Named Entity Recognition (NER)** and **text classification**. The system extracts skills, education, and work experience from resumes and predicts the most likely job category, assisting recruiters in faster and more consistent candidate evaluation.

---

## 📌 Project Overview

### Problem Statement
Manual resume screening is **time-consuming and inconsistent**, often leading to overlooked qualifications and recruiter fatigue. This project demonstrates how NLP can **automate resume analysis**, improving **speed, consistency, and objectivity** in hiring.

### Objectives
1. Build a system to extract and summarize key resume elements (skills, education, work experience).  
2. Apply **NER** and **classification** to automate resume analysis.  
3. Generate structured output data for filtering, visualization, and HR tool integration.  

### NLP Task Categories
- **NER (Named Entity Recognition):** Detect technical and soft skills, job titles, and education.  
- **Text Classification:** Predict resume job category.  
- **Information Extraction:** Structure resume content.  
- **Text Preprocessing:** Clean and standardize raw text.  

---

## 📂 Scope & Limitations

**Scope**
- Focus on technical/professional resumes (English only).  
- Covers 25 predefined job categories.  
- Extracts common technical and soft skills.  
- Outputs structured JSON + visualization (skill distribution).  

**Limitations**
- Not designed for creative/graphic resumes.  
- Accuracy may drop on image-based resumes.  
- Assists recruiters, does not replace human decision-making.  

---

## 🗂 Dataset

- **File:** `UpdatedResumeDataset.csv`  
- **Samples:** 962 resumes  
- **Format:** CSV with two columns:
  - `Category` → Job category label (25 total)  
  - `Resume` → Resume text  

Job categories span **technical fields** (Data Science, Java/Python, DevOps), **engineering**, **business**, **creative**, and **specialized domains** (legal, healthcare).

---

## ⚙️ Methodology

**Pipeline (5 Stages):**
1. **Input Processing** → Accept `.pdf` and `.docx` resumes, extract text.  
2. **Text Preprocessing** → Clean, tokenize, lemmatize, and standardize.  
3. **Dual Analysis** →  
   - Extract skills via SpaCy NER  
   - Classify job categories using SVM + TF-IDF  
4. **Results Integration** → Merge skills + category predictions.  
5. **Output** → JSON + charts (skill distribution).  

**Experimental Design**
- Compared **Logistic Regression, Random Forest, and SVM**.  
- Used **5-fold cross-validation** to avoid overfitting.  
- Evaluated with **accuracy, macro F1, weighted F1**.  

---

## 🏗 Model Architecture

- **NER Component:**  
  - Uses SpaCy `en_core_web_sm`  
  - Extracts technical + soft skills (e.g., Python, React, teamwork)  

- **Classification Component:**  
  - TF-IDF vectorization (1,000 features)  
  - Classifier: **SVM (Support Vector Machine)**  
  - Outperforms Logistic Regression and Random Forest in balance  

---

## 📊 Results

**Final Model Performance:**
- Validation Accuracy: **79.17%**  
- Test Accuracy: **80.00%**  
- Macro F1-score: **0.73**  
- Weighted F1-score: **0.77**  

**Interpretation:**  
- Handles diverse resume formats effectively.  
- Performs well in well-represented job categories.  
- Struggles slightly with rare/underrepresented categories.  

---

## 🛠 Tech Stack

- **Language:** Python 3.10  
- **Libraries:** SpaCy, scikit-learn, pandas, matplotlib, seaborn  
- **Doc Processing:** PyMuPDF, python-docx  
- **Environment:** VS Code  

---

## 🚀 Running the App

1. Clone this repository:
   ```bash
   git clone https://github.com/your-username/natural-language-processing-school-projects.git
   cd natural-language-processing-school-projects/resume_classifier_app
