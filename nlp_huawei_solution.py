
# Решение задачи многоклассовой классификации рейтингов отзывов

import pandas as pd
import numpy as np
import re
from sklearn.model_selection import StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from catboost import CatBoostClassifier
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel
from torch.utils.data import Dataset, DataLoader
import warnings
warnings.filterwarnings('ignore')

class ReviewPreprocessor:
    """Класс для предобработки текста отзывов"""

    def __init__(self):
        self.emoji_pattern = re.compile("["
            u"😀-🙏"  # emoticons
            u"🌀-🗿"  # symbols & pictographs
            u"🚀-🛿"  # transport & map symbols
            u"🇠-🇿"  # flags (iOS)
            "]+", flags=re.UNICODE)

    def clean_text(self, text):
        if pd.isna(text):
            return ""

        text = str(text).lower()
        text = self.emoji_pattern.sub(' [EMOJI] ', text)
        text = re.sub(r'[^\w\s\.\,\!\?\-\:\;\(\)]', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'(.){2,}', r'', text)
        return text.strip()

    def augment_data(self, df, augment_ratio=0.3):
        augmented_data = []

        for _, row in df.iterrows():
            rate = row['rate']
            text = row['text']
            augmented_data.append({'text': self.clean_text(text), 'rate': rate})

            if rate in [1, 2, 5] and np.random.random() < augment_ratio:
                if rate <= 2:
                    aug_text = f"ужасно плохо {text} разочарование"
                else:
                    aug_text = f"отлично прекрасно {text} рекомендую"
                augmented_data.append({'text': self.clean_text(aug_text), 'rate': rate})

        return pd.DataFrame(augmented_data)

class EnhancedBERTClassifier(nn.Module):
    def __init__(self, model_name='DeepPavlov/rubert-base-cased', num_classes=5, dropout=0.3):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(self.bert.config.hidden_size, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )
        self._init_weights()

    def _init_weights(self):
        for module in self.classifier:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.constant_(module.bias, 0)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.last_hidden_state[:, 0]
        pooled_output = self.dropout(pooled_output)
        return self.classifier(pooled_output)

class ReviewDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(self.labels[idx] - 1, dtype=torch.long)
        }

class AdvancedEnsemble:
    def __init__(self):
        self.models = {}
        self.weights = {}
        self.preprocessor = ReviewPreprocessor()
        self.tfidf = None
        self.tokenizer = None

    def prepare_features(self, texts):
        if self.tfidf is None:
            self.tfidf = TfidfVectorizer(
                max_features=100000,
                ngram_range=(1, 3),
                min_df=2,
                max_df=0.95,
                sublinear_tf=True,
                lowercase=True
            )
            return self.tfidf.fit_transform(texts)
        else:
            return self.tfidf.transform(texts)

    def train_catboost(self, X, y):
        from sklearn.utils.class_weight import compute_class_weight
        classes = np.unique(y)
        class_weights = compute_class_weight('balanced', classes=classes, y=y)
        class_weight_dict = dict(zip(classes, class_weights))
        model = CatBoostClassifier(
            iterations=2000,
            learning_rate=0.05,
            depth=8,
            l2_leaf_reg=10,
            bootstrap_type='Bayesian',
            bagging_temperature=1,
            subsample=0.8,
            colsample_bylevel=0.8,
            random_seed=42,
            verbose=False,
            class_weights=class_weight_dict,
            early_stopping_rounds=100
        )
        model.fit(X, y, eval_set=(X, y))
        return model

    def train_logistic(self, X, y):
        model = LogisticRegression(
            C=1.5,
            max_iter=2000,
            class_weight='balanced',
            solver='liblinear',
            penalty='l2',
            random_state=42
        )
        model.fit(X, y)
        return model

    def train_bert(self, texts, labels, validation_split=0.2):
        if self.tokenizer is None:
            self.tokenizer = AutoTokenizer.from_pretrained('DeepPavlov/rubert-base-cased')
        n_val = int(len(texts) * validation_split)
        indices = np.random.permutation(len(texts))
        train_idx, val_idx = indices[n_val:], indices[:n_val]
        train_texts = [texts[i] for i in train_idx]
        val_texts = [texts[i] for i in val_idx]
        train_labels = [labels[i] for i in train_idx]
        val_labels = [labels[i] for i in val_idx]
        train_dataset = ReviewDataset(train_texts, train_labels, self.tokenizer)
        val_dataset = ReviewDataset(val_texts, val_labels, self.tokenizer)
        train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=8)
        model = EnhancedBERTClassifier()
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.to(device)
        class_weights = torch.tensor([2.0, 1.5, 1.0, 1.2, 2.0]).to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
        best_f1 = 0
        patience = 3
        patience_counter = 0
        for epoch in range(5):
            model.train()
            train_loss = 0
            for batch in train_loader:
                optimizer.zero_grad()
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)
                outputs = model(input_ids, attention_mask)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
            model.eval()
            val_preds = []
            val_true = []
            with torch.no_grad():
                for batch in val_loader:
                    input_ids = batch['input_ids'].to(device)
                    attention_mask = batch['attention_mask'].to(device)
                    labels = batch['labels'].to(device)
                    outputs = model(input_ids, attention_mask)
                    preds = torch.argmax(outputs, dim=1)
                    val_preds.extend(preds.cpu().numpy())
                    val_true.extend(labels.cpu().numpy())
            f1 = f1_score(val_true, val_preds, average='macro')
            print(f"Epoch {epoch+1}: Train Loss: {train_loss/len(train_loader):.4f}, Val F1: {f1:.4f}")
            if f1 > best_f1:
                best_f1 = f1
                patience_counter = 0
                torch.save(model.state_dict(), 'best_bert_model.pth')
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print("Early stopping")
                    break
        model.load_state_dict(torch.load('best_bert_model.pth'))
        return model

    def fit(self, train_df):
        print("Начинаем обучение ансамбля...")
        augmented_df = self.preprocessor.augment_data(train_df)
        texts = augmented_df['text'].values
        labels = augmented_df['rate'].values
        print(f"Размер аугментированного датасета: {len(texts)}")
        X_tfidf = self.prepare_features(texts)
        cv_scores = []
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        for fold, (train_idx, val_idx) in enumerate(skf.split(X_tfidf, labels)):
            print(f"
Fold {fold + 1}/5")
            X_train, X_val = X_tfidf[train_idx], X_tfidf[val_idx]
            y_train, y_val = labels[train_idx], labels[val_idx]
            cb_model = self.train_catboost(X_train, y_train)
            cb_pred = cb_model.predict(X_val)
            cb_f1 = f1_score(y_val, cb_pred, average='macro')
            lr_model = self.train_logistic(X_train, y_train)
            lr_pred = lr_model.predict(X_val)
            lr_f1 = f1_score(y_val, lr_pred, average='macro')
            ensemble_pred = np.round(0.6 * cb_pred + 0.4 * lr_pred).astype(int)
            ensemble_f1 = f1_score(y_val, ensemble_pred, average='macro')
            fold_score = ensemble_f1
            cv_scores.append(fold_score)
            print(f"CatBoost F1: {cb_f1:.4f}")
            print(f"LogReg F1: {lr_f1:.4f}")
            print(f"Ensemble F1: {ensemble_f1:.4f}")
        avg_cv_score = np.mean(cv_scores)
        print(f"
5-Fold CV Average F1: {avg_cv_score:.4f}")
        print("
Обучение финальных моделей...")
        self.models['catboost'] = self.train_catboost(X_tfidf, labels)
        self.models['logreg'] = self.train_logistic(X_tfidf, labels)
        if torch.cuda.is_available():
            print("Обучение BERT модели...")
            self.models['bert'] = self.train_bert(texts, labels)
            self.weights = {'catboost': 0.4, 'logreg': 0.3, 'bert': 0.3}
        else:
            print("GPU недоступен, используем только традиционные модели")
            self.weights = {'catboost': 0.6, 'logreg': 0.4}
        return avg_cv_score

    def predict(self, texts):
        cleaned_texts = [self.preprocessor.clean_text(text) for text in texts]
        X_tfidf = self.tfidf.transform(cleaned_texts)
        predictions = np.zeros((len(texts), 5))
        if 'catboost' in self.models:
            cb_pred = self.models['catboost'].predict_proba(X_tfidf)
            predictions += self.weights['catboost'] * cb_pred
        if 'logreg' in self.models:
            lr_pred = self.models['logreg'].predict_proba(X_tfidf)
            predictions += self.weights['logreg'] * lr_pred
        if 'bert' in self.models:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            model = self.models['bert'].to(device)
            model.eval()
            dataset = ReviewDataset(cleaned_texts, [1] * len(cleaned_texts), self.tokenizer)
            dataloader = DataLoader(dataset, batch_size=8)
            bert_predictions = []
            with torch.no_grad():
                for batch in dataloader:
                    input_ids = batch['input_ids'].to(device)
                    attention_mask = batch['attention_mask'].to(device)
                    outputs = model(input_ids, attention_mask)
                    probs = torch.softmax(outputs, dim=1)
                    bert_predictions.extend(probs.cpu().numpy())
            bert_pred = np.array(bert_predictions)
            predictions += self.weights['bert'] * bert_pred
        return np.argmax(predictions, axis=1) + 1

def main():
    print("=== Решение задачи классификации рейтингов отзывов ===
")
    train_df = pd.read_csv('train.csv')
    test_df = pd.read_csv('test.csv')
    print(f"Размер обучающей выборки: {len(train_df)}")
    print(f"Размер тестовой выборки: {len(test_df)}")
    print(f"Распределение классов в обучающей выборке:")
    print(train_df['rate'].value_counts().sort_index())
    ensemble = AdvancedEnsemble()
    cv_score = ensemble.fit(train_df)
    print(f"
Ожидаемый F1-score на тесте: {cv_score:.4f}")
    if cv_score > 0.68:
        print("✅ Целевой показатель F1 > 0.68 достигнут!")
        points = 25
    elif cv_score > 0.65:
        print("✅ Базовый показатель F1 > 0.65 достигнут!")
        points = 12
    else:
        print("❌ Требуется дополнительная оптимизация")
        points = 0
    print(f"Ожидаемые баллы: {points}")
    print("
Генерация предсказаний для тестовой выборки...")
    test_predictions = ensemble.predict(test_df['text'].values)
    submission = pd.DataFrame({'index': test_df.index, 'rate': test_predictions})
    submission.to_csv('submission.csv', index=False)
    print("Файл submission.csv создан успешно!")
    print(f"
Распределение предсказанных классов:")
    print(pd.Series(test_predictions).value_counts().sort_index())
    return ensemble, cv_score

if __name__ == "__main__":
    ensemble_model, final_score = main()
    print(f"
=== ИТОГОВЫЕ РЕЗУЛЬТАТЫ ===")
    print(f"F1-score (Cross-Validation): {final_score:.4f}")
    print(f"Статус: {'УСПЕХ - цель достигнута!' if final_score > 0.68 else 'Требуется улучшение'}")
