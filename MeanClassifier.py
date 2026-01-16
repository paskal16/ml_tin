import numpy as np
import pandas as pd
import shelve
from sklearn.metrics import roc_auc_score
import warnings

warnings.filterwarnings('ignore', category=RuntimeWarning)


class MeanClassifier:
    def __init__(self, alpha=1, grid=None, metric=roc_auc_score):
        self.alpha = alpha
        self.grid = list(np.arange(0, 50, 0.5)) if grid is None else grid
        self.metric = metric

    def fit_predict(self, df, by, target, cv):
        if type(by) != list:
            by = [by]
        self.by = by

        df = df[[target] + by].copy()
        df.index.name = '__id__'
        index = df.index
        df.reset_index(inplace=True)

        from sklearn.model_selection import StratifiedKFold
        y = df[target].values
        if hasattr(cv, 'split'):
            folds_array = np.zeros(len(df), dtype=int)
            for fold_num, (_, test_idx) in enumerate(cv.split(df, y)):
                folds_array[test_idx] = fold_num
            df['_folds'] = folds_array
            n_folds = cv.n_splits if hasattr(cv, 'n_splits') else 5
        else:
            df['_folds'] = cv
            n_folds = len(np.unique(cv))

        df.set_index(by + ['_folds'], inplace=True)

        levels = list(range(len(by)))
        levels_all = levels + [len(levels)]

        self.prior = df[target].mean()
        prior_fld = df.groupby(level=-1)[target].mean()
        grp = df.groupby(level=levels_all)[target].agg(['sum', 'count'])

        grp_fld = []
        for i in range(n_folds):
            fold_stats = grp.drop(i, level=-1, axis=0).groupby(level=levels).sum().reset_index()
            fold_stats['_folds'] = i
            fold_stats.set_index(by + ['_folds'], inplace=True)
            grp_fld.append(fold_stats)

        grp_fld = pd.concat(grp_fld)
        df = df.join(grp_fld)
        df.reset_index(inplace=True)
        df.set_index(index.name, inplace=True)

        prior_fld_series = pd.Series(prior_fld)
        df['_folds_mapped'] = df['_folds'].map(prior_fld_series)
        prior_fld_vals = df['_folds_mapped'].fillna(self.prior).values

        df = df.loc[index]
        Y = df[target].values
        sum_target = df['sum'].fillna(0).values
        count_target = df['count'].fillna(0).values

        count_target_safe = count_target.copy()
        count_target_safe[count_target_safe == 0] = 1e-10

        self.scores = []
        best_score = -np.inf
        best_pred = None

        for a in self.grid:
            denom = count_target_safe + a
            denom[denom == 0] = 1e-10
            X = (sum_target + prior_fld_vals * a) / denom

            if np.any(np.isnan(X)) or np.any(np.isinf(X)):
                score = -np.inf
            else:
                score = self.metric(Y, X)

            self.scores.append(score)
            if score > best_score:
                self.alpha = a
                best_pred = X
                best_score = score

        if best_pred is None:
            best_pred = np.full(len(Y), self.prior)
            self.alpha = self.grid[0] if self.grid else 1

        self.grp = grp.groupby(level=levels).sum()
        return best_pred

    def predict(self, df):
        if not hasattr(self, 'grp'):
            return pd.Series(np.full(len(df), self.prior), index=df.index)

        res = pd.merge(
            df[self.by],
            self.grp,
            how='left',
            left_on=self.by,
            right_index=True
        )[['sum', 'count']].fillna(0)

        denom = res['count'] + self.alpha
        denom[denom == 0] = 1e-10
        return (res['sum'] + self.prior * self.alpha) / denom

    def save(self, filename):
        db = shelve.open(filename)
        for k in self.__dict__.keys():
            db[k] = self.__dict__[k]
        db.close()
        return self

    def load(self, filename):
        db = shelve.open(filename)
        for k in db.keys():
            self.__dict__[k] = db[k]
        db.close()
        return self
