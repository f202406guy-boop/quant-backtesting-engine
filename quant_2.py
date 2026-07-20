def backtester_without_TC(weights_df):
    train_data = pd.read_csv("C:\\Users\\Administrator\\Downloads\\train_data.csv")
    crossval_data = pd.read_csv("C:\\Users\\Administrator\\Downloads\\cross_val_data.csv")
    data = pd.concat([train_data, crossval_data], axis=0).reset_index(drop=True)
    weights_df = weights_df.fillna(0)

    start_date = 3500
    end_date = 3999

    initial_notional = 1

    df_returns = pd.DataFrame()

    for i in range(0, 20):
        data_symbol = data[data['Symbol'] == i]
        data_symbol = data_symbol['Close']
        data_symbol = data_symbol.reset_index(drop=True)
        data_symbol = data_symbol / data_symbol.shift(1) - 1
        df_returns = pd.concat([df_returns, data_symbol], axis=1, ignore_index=True)

    df_returns = df_returns.fillna(0)

    weights_df = weights_df.loc[start_date:end_date]
    df_returns = df_returns.loc[start_date:end_date]

    df_returns = weights_df.mul(df_returns)

    notional = initial_notional

    returns = []

    for date in range(start_date, end_date + 1):
        returns.append(df_returns.loc[date].values.sum())
        notional = notional * (1 + returns[date - start_date])

    net_return = ((notional - initial_notional) / initial_notional) * 100
    sharpe_ratio = (pd.DataFrame(returns).mean().values[0]) / pd.DataFrame(returns).std().values[0]

    return [net_return, sharpe_ratio]


def task1_Strategy1():
    train_data = pd.read_csv("C:\\Users\\Administrator\\Downloads\\train_data.csv")
    crossval_data = pd.read_csv("C:\\Users\\Administrator\\Downloads\\cross_val_data.csv")
    data = pd.concat([train_data, crossval_data], axis=0).reset_index(drop=True)

    closes_list = [data.loc[data['Symbol'] == s, 'Close'].reset_index(drop=True) for s in range(20)]
    closes = pd.concat(closes_list, axis=1)
    closes.columns = range(20)
    n_days = len(closes)

    train_days = 3500
    weeks = train_days // 5

    mean_weekly_per_stock = np.zeros(20)
    for s in range(20):
        cs = closes.iloc[:train_days, s].values
        weekly_r = []
        prev_close = 1.0
        for k in range(1, weeks + 1):
            curr_idx = 5 * k - 1
            curr_close = cs[curr_idx]
            if prev_close == 0 or np.isnan(prev_close) or np.isnan(curr_close):
                wr = np.nan
            else:
                wr = (curr_close - prev_close) / prev_close
            weekly_r.append(wr)
            prev_close = curr_close
        mean_weekly_per_stock[s] = np.nanmean(weekly_r)

    order = np.argsort(-mean_weekly_per_stock)
    top6 = order[:6]
    bot6 = order[-6:]
    w_train = np.zeros(20)
    w_train[top6] = -1.0 / 6.0
    w_train[bot6] = 1.0 / 6.0

    output_df = pd.DataFrame(0.0, index=range(n_days), columns=range(20))
    for t in range(3500, min(4000, n_days)):
        output_df.loc[t] = w_train

        return output_df


def task1_Strategy2():
    train_data = pd.read_csv("C:\\Users\\Administrator\\Downloads\\train_data.csv")
    crossval_data = pd.read_csv("C:\\Users\\Administrator\\Downloads\\cross_val_data.csv")
    data = pd.concat([train_data, crossval_data], axis=0).reset_index(drop=True)

    closes_list = [data.loc[data['Symbol'] == s, 'Close'].reset_index(drop=True) for s in range(20)]
    closes = pd.concat(closes_list, axis=1)
    closes.columns = range(20)
    n_days = len(closes)

    sma = closes.rolling(window=5).mean()
    lma = closes.rolling(window=30).mean()
    rel = (sma - lma) / lma

    output_df = pd.DataFrame(0.0, index=range(n_days), columns=range(20))
    for t in range(3500, min(4000, n_days)):
        scores = rel.iloc[t - 1].values
        if not np.all(np.isfinite(scores)):
            scores = np.where(np.isfinite(scores), scores, -np.inf)
        order = np.argsort(-scores)
        top5 = order[:5]
        bot5 = order[-5:]
        w = np.zeros(20)
        w[top5] = -1.0 / 5.0
        w[bot5] = 1.0 / 5.0
        output_df.loc[t] = w

    return output_df


def task1_Strategy3():
    train_data = pd.read_csv("C:\\Users\\Administrator\\Downloads\\train_data.csv")
    crossval_data = pd.read_csv("C:\\Users\\Administrator\\Downloads\\cross_val_data.csv")
    output_df = pd.DataFrame()  # output_df is the output dataframe containing weights
    data = pd.concat([train_data, crossval_data], axis=0).reset_index(drop=True)

    closes_list = [data.loc[data['Symbol'] == s, 'Close'].reset_index(drop=True) for s in range(20)]
    closes = pd.concat(closes_list, axis=1)
    closes.columns = range(20)
    n_days = len(closes)

    roc = (closes - closes.shift(7)) / closes.shift(7)

    output_df = pd.DataFrame(0.0, index=range(n_days), columns=range(20))
    for t in range(3500, min(4000, n_days)):
        scores = roc.iloc[t - 1].values
        scores = np.where(np.isfinite(scores), scores, -np.inf)
        order = np.argsort(-scores)
        top4 = order[:4]
        bot4 = order[-4:]
        w = np.zeros(20)
        w[top4] = -1.0 / 4.0
        w[bot4] = 1.0 / 4.0
        output_df.loc[t] = w
    return output_df


def task1_Strategy4():
    train_data = pd.read_csv("C:\\Users\\Administrator\\Downloads\\train_data.csv")
    crossval_data = pd.read_csv("C:\\Users\\Administrator\\Downloads\\cross_val_data.csv")
    data = pd.concat([train_data, crossval_data], axis=0).reset_index(drop=True)

    closes_list = [data.loc[data['Symbol'] == s, 'Close'].reset_index(drop=True) for s in range(20)]
    closes = pd.concat(closes_list, axis=1)
    closes.columns = range(20)
    n_days = len(closes)

    sma21 = closes.rolling(window=21).mean()
    std21 = closes.rolling(window=21).std()
    res = sma21 + 3 * std21
    sup = sma21 - 3 * std21
    prox_res = (closes - res) / res
    prox_sup = (closes - sup) / sup

    output_df = pd.DataFrame(0.0, index=range(n_days), columns=range(20))
    for t in range(3500, min(4000, n_days)):
        ps = prox_sup.iloc[t - 1].values
        pr = prox_res.iloc[t - 1].values
        ps = np.where(np.isfinite(ps), ps, np.inf)
        pr = np.where(np.isfinite(pr), pr, -np.inf)
        sup_order = np.argsort(ps)
        longs = sup_order[:4]
        rem = [i for i in range(20) if i not in longs]
        pr_rem = pr[rem]
        res_order = np.argsort(-pr_rem)
        shorts = [rem[i] for i in res_order[:4]]
        w = np.zeros(20)
        w[longs] = 1.0 / 4.0
        w[shorts] = -1.0 / 4.0
        output_df.loc[t] = w

    return output_df


def task1_Strategy5():
    train_data = pd.read_csv("C:\\Users\\Administrator\\Downloads\\train_data.csv")
    crossval_data = pd.read_csv("C:\\Users\\Administrator\\Downloads\\cross_val_data.csv")
    data = pd.concat([train_data, crossval_data], axis=0).reset_index(drop=True)

    closes_list = [data.loc[data['Symbol'] == s, 'Close'].reset_index(drop=True) for s in range(20)]
    closes = pd.concat(closes_list, axis=1)
    closes.columns = range(20)
    n_days = len(closes)

    low14 = closes.rolling(window=14).min()
    high14 = closes.rolling(window=14).max()
    k = (closes - low14) / (high14 - low14)

    output_df = pd.DataFrame(0.0, index=range(n_days), columns=range(20))
    for t in range(3500, min(4000, n_days)):
        scores = k.iloc[t - 1].values
        scores = np.where(np.isfinite(scores), scores, -np.inf)
        order = np.argsort(scores)
        bot3 = order[:3]
        top3 = order[-3:]
        w = np.zeros(20)
        w[bot3] = 1.0 / 3.0
        w[top3] = -1.0 / 3.0
        output_df.loc[t] = w

    return output_df


def task1():
    Strategy1 = task1_Strategy1()
    Strategy2 = task1_Strategy2()
    Strategy3 = task1_Strategy3()
    Strategy4 = task1_Strategy4()
    Strategy5 = task1_Strategy5()

    performanceStrategy1 = backtester_without_TC(Strategy1)
    performanceStrategy2 = backtester_without_TC(Strategy2)
    performanceStrategy3 = backtester_without_TC(Strategy3)
    performanceStrategy4 = backtester_without_TC(Strategy4)
    performanceStrategy5 = backtester_without_TC(Strategy5)

    output_df = pd.DataFrame(
        [performanceStrategy1, performanceStrategy2, performanceStrategy3,
         performanceStrategy4, performanceStrategy5],
        index=['Strategy1', 'Strategy2', 'Strategy3', 'Strategy4', 'Strategy5'],
        columns=['Net Return', 'Sharpe Ratio']
    )

    print(output_df)
    output_df.to_csv('task1.csv')
    return


task1()
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler


def create_features_targets(feature_window=5, label_window=1):
    train_data = pd.read_csv("C:\\Users\\Administrator\\Downloads\\train_data.csv")
    crossval_data = pd.read_csv("C:\\Users\\Administrator\\Downloads\\cross_val_data.csv")
    data = pd.concat([train_data, crossval_data], axis=0).reset_index(drop=True)

    df_returns = pd.DataFrame()
    for i in range(20):
        s = data[data['Symbol'] == i]['Close'].reset_index(drop=True)
        r = s / s.shift(1) - 1
        df_returns = pd.concat([df_returns, r], axis=1, ignore_index=True)
    df_returns = df_returns.fillna(0)

    closes_list = [data.loc[data['Symbol'] == s, 'Close'].reset_index(drop=True) for s in range(20)]
    closes = pd.concat(closes_list, axis=1)
    closes.columns = range(20)
    n_days = len(closes)

    sma, lma = closes.rolling(5).mean(), closes.rolling(30).mean()
    rel = (sma - lma) / lma
    w2 = pd.DataFrame(0.0, index=range(n_days), columns=range(20))
    for t in range(30, n_days):
        scores = rel.iloc[t - 1].values
        scores = np.where(np.isfinite(scores), scores, -np.inf)
        order = np.argsort(-scores)
        w = np.zeros(20)
        w[order[:5]], w[order[-5:]] = -1/5, 1/5
        w2.loc[t] = w

    roc = (closes - closes.shift(7)) / closes.shift(7)
    w3 = pd.DataFrame(0.0, index=range(n_days), columns=range(20))
    for t in range(7, n_days):
        scores = roc.iloc[t - 1].values
        scores = np.where(np.isfinite(scores), scores, -np.inf)
        order = np.argsort(-scores)
        w = np.zeros(20)
        w[order[:4]], w[order[-4:]] = -1/4, 1/4
        w3.loc[t] = w

    sma21, std21 = closes.rolling(21).mean(), closes.rolling(21).std()
    res, sup = sma21 + 3*std21, sma21 - 3*std21
    prox_res, prox_sup = (closes - res)/res, (closes - sup)/sup
    w4 = pd.DataFrame(0.0, index=range(n_days), columns=range(20))
    for t in range(21, n_days):
        ps, pr = prox_sup.iloc[t - 1].values, prox_res.iloc[t - 1].values
        ps, pr = np.where(np.isfinite(ps), ps, np.inf), np.where(np.isfinite(pr), pr, -np.inf)
        longs = np.argsort(ps)[:4]
        rem = [i for i in range(20) if i not in longs]
        shorts = [rem[i] for i in np.argsort(-pr[rem])[:4]]
        w = np.zeros(20)
        w[longs], w[shorts] = 1/4, -1/4
        w4.loc[t] = w

    low14, high14 = closes.rolling(14).min(), closes.rolling(14).max()
    k = (closes - low14) / (high14 - low14)
    w5 = pd.DataFrame(0.0, index=range(n_days), columns=range(20))
    for t in range(14, n_days):
        scores = k.iloc[t - 1].values
        scores = np.where(np.isfinite(scores), scores, -np.inf)
        order = np.argsort(scores)
        w = np.zeros(20)
        w[order[:3]], w[order[-3:]] = 1/3, -1/3
        w5.loc[t] = w

    wdfs = [w2, w3, w4, w5]
    strat_returns_all = np.array([(w * df_returns).sum(axis=1).values for w in wdfs])

    X_list, Y_list = [], []
    for t in range(feature_window, 3500 - label_window):
        feats = []
        for s in range(4):
            window_vals = strat_returns_all[s, t-feature_window:t]
            feats.append(np.nanmean(window_vals))
            feats.append(np.nanstd(window_vals))
        X_list.append(feats)
        Y_list.append(strat_returns_all[:, t:t+label_window].sum(axis=1))

    X, Y = np.array(X_list), np.array(Y_list)
    print("Average future returns per strategy in training:", np.nanmean(Y, axis=0))
    label_counts = np.bincount(np.argmax(Y, axis=1), minlength=4)
    print("Label distribution (times each strategy was best):", label_counts)
    return X, Y, strat_returns_all, wdfs, df_returns

def train_regression(X, Y):
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    models = []
    for i in range(Y.shape[1]):
        m = LinearRegression()
        m.fit(Xs, Y[:, i])
        models.append(m)
    print("Trained regression models for 4 strategies")
    return models, scaler

def softmax(x, temp=1.0):
    x = np.array(x, dtype=float)
    x = x - np.nanmax(x)
    ex = np.exp(x / temp)
    ex[np.isnan(ex)] = 0.0
    return ex / (np.nansum(ex) + 1e-12)

def build_task2_weights_from_model_softmax(models, scaler, strat_returns_all, wdfs, df_returns, feature_window=5, temp=1.0):
    n_days = df_returns.shape[0]
    output_df = pd.DataFrame(0.0, index=range(n_days), columns=range(20))
    for t in range(3500, min(4000, n_days)):
        feats = []
        for s in range(4):
            window_vals = strat_returns_all[s, t-feature_window:t]
            feats.append(np.nanmean(window_vals))
            feats.append(np.nanstd(window_vals))
        Xs = scaler.transform(np.array(feats).reshape(1, -1))
        preds = np.array([m.predict(Xs)[0] for m in models])
        probs = softmax(preds, temp=temp)
        final_w = np.zeros(20)
        for s in range(4):
            final_w += probs[s] * wdfs[s].loc[t].values
        output_df.loc[t] = final_w
    return output_df

def optimize_temp(feature_window=5, label_window=1, temps=[0.25, 0.5, 1.0, 2.0, 5.0], metric="sharpe"):
    X, Y, strat_returns_all, wdfs, df_returns = create_features_targets(feature_window, label_window)
    models, scaler = train_regression(X, Y)
    best_perf, best_temp, best_weights = None, None, None
    for temp in temps:
        weights_df = build_task2_weights_from_model_softmax(models, scaler, strat_returns_all, wdfs, df_returns, feature_window, temp=temp)
        perf = backtester_without_TC(weights_df)
        if metric == "sharpe":
            score = perf[1]
        else:
            score = perf[0]
        print(f"Temp {temp}: Return={perf[0]:.2f}%, Sharpe={perf[1]:.2f}")
        if best_perf is None or score > best_perf:
            best_perf, best_temp, best_weights = score, temp, weights_df
    print(f"Best temp={best_temp}, Best {metric}={best_perf:.2f}")
    return best_temp, best_weights

def task2_regression_softmax(feature_window=5, label_window=1, temps=[0.25, 0.5, 1.0, 2.0, 5.0], metric="sharpe"):
    best_temp, best_weights = optimize_temp(feature_window, label_window, temps, metric)
    perf = backtester_without_TC(best_weights)
    print(f"Final Net Return: {perf[0]:.2f}%, Sharpe: {perf[1]:.2f}")
    best_weights.to_csv("task2_regression_softmax_weights.csv", index=True)
    pd.DataFrame({'Net Return':[perf[0]], 'Sharpe Ratio':[perf[1]]}).to_csv("task2_regression_softmax_performance.csv", index=False)
    return best_temp, best_weights, perf

best_temp, best_weights, perf = task2_regression_softmax(feature_window=5, label_window=1, metric="return")