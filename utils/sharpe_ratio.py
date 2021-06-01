import numpy as np

def sharpe_ratio(true_ret, pred_ret, rf, quantile=0.1):
    """Calculates Long-Short-Portfolio returns, i.e. shorting the lower 10%-decile and going long on the upper 10%-decile of return predictions.
    Idea is to invest $1 in every stock. Zero-Net-Investment.
    """
    short_quantile_ret = np.quantile(pred_ret, quantile)
    long_quantile_ret = np.quantile(pred_ret, 1-quantile)
    
    short_index = np.where(pred_ret < short_quantile_ret)[0]
    long_index = np.where(pred_ret > long_quantile_ret)[0]
    
    portfolio_ret = true_ret[long_index] - true_ret[short_index]
    exp_ret =  np.mean(portfolio_ret)
    sd_ret = np.std(portfolio_ret)
    return (exp_ret - rf) / sd_ret, exp_ret, sd_ret