from tracemalloc import start
import numpy as np
from sklearn.linear_model import LinearRegression
from scipy.optimize import differential_evolution
import matplotlib.pyplot as plt
import rpy2.robjects as ro

ro.r('source("armax_garchx.r")')
fit_armax_garchx = ro.globalenv['fit_armax_garchx_model']
forecast_armax_garchx = ro.globalenv['forecast_armax_garchx']


def infer_ou_parameters(data: np.ndarray) -> tuple:
    y = data[1:]
    x = data[:-1].reshape(-1, 1)

    model = LinearRegression()
    model.fit(x, y)

    alpha = model.intercept_
    beta = model.coef_[0]

    theta = -np.log(beta)
    mu = alpha / (1 - beta)

    predictions = model.predict(x)
    residuals = y - predictions
    sigma = np.std(residuals) * np.sqrt(2 * theta / (1 - beta**2))

    return theta, mu, sigma


def calculate_elasticity_ratio(price1: np.ndarray, price2: np.ndarray) -> float:
    return np.linalg.lstsq(np.log(price2.reshape(-1, 1)), np.log(price1), rcond=None)[0][0]


def statistical_arbitrage_backtesting(price1: np.ndarray,
                                      price2: np.ndarray,
                                      entry_z: float,
                                      exit_z: float,
                                      stop_loss_delta: float,
                                      transaction_cost: float = 0.0005,
                                      annualized_interest_rate: float = 0.05,
                                      annualized_short_interest_rate: float = 0.02,
                                      rolling_window: int = 252
                                      ) -> tuple:
    spread = np.zeros_like(price1)
    z_score = np.zeros_like(spread)
    position = np.zeros_like(spread)
    signal = np.zeros_like(spread)
    
    spread[0:2] = np.log(price1[0:2]) - calculate_elasticity_ratio(price1[0:2], price2[0:2]) * np.log(price2[0:2])
    z_score[0:2] = 0
    
    current_cash = 1
    asset1_units = np.zeros_like(spread)
    asset2_units = np.zeros_like(spread)
    cash_units = np.zeros_like(spread)
    portfolio_values = np.zeros_like(spread)
    portfolio_values[0] = current_cash
    portfolio_values[1] = current_cash
    cash_units[0] = current_cash
    cash_units[1] = current_cash
    
    for t in range(2, len(spread)):
        start_idx = max(0, t - rolling_window)
        elasticity_ratio = calculate_elasticity_ratio(price1[start_idx:t], price2[start_idx:t])
        spread[t] = np.log(price1[t]) - elasticity_ratio * np.log(price2[t])
        theta, mu, sigma = infer_ou_parameters(spread[start_idx:t])
        z_score[t] = (spread[t] - mu) / sigma
        current_cash *= (1 + annualized_interest_rate / 252)
        if position[t-1] == 0:
            if z_score[t] > entry_z:
                signal[t] = -1
                position[t] = -1
                dollar2 = current_cash
                dollar1 = dollar2 / elasticity_ratio
                unit2 = dollar2 / (price2[t] * (1 + transaction_cost))
                current_cash -= unit2 * price2[t] * (1 + transaction_cost)
                asset2_units[t] = unit2
                unit1 = dollar1 / (price1[t] * (1 - transaction_cost))
                current_cash += unit1 * price1[t] * (1 - transaction_cost)
                asset1_units[t] = -unit1
            elif z_score[t] < -entry_z:
                signal[t] = 1
                position[t] = 1
                dollar1 = current_cash
                dollar2 = dollar1 * elasticity_ratio
                unit1 = dollar1 / (price1[t] * (1 + transaction_cost))
                current_cash -= unit1 * price1[t] * (1 + transaction_cost)
                asset1_units[t] = unit1
                unit2 = dollar2 / (price2[t] * (1 - transaction_cost))
                current_cash += unit2 * price2[t] * (1 - transaction_cost)
                asset2_units[t] = -unit2
            else:
                position[t] = 0
        elif position[t-1] == 1:
            current_cash -= annualized_short_interest_rate / 252 * np.abs(asset2_units[t-1]) * price2[t]
            if (z_score[t] >= - exit_z) or (z_score[t] < -entry_z - stop_loss_delta):
                signal[t] = -1
                position[t] = 0
                current_cash += asset1_units[t-1] * price1[t] * (1 - transaction_cost)
                current_cash += asset2_units[t-1] * price2[t] * (1 + transaction_cost)
                asset1_units[t] = 0
                asset2_units[t] = 0
            else:
                position[t] = 1
                asset1_units[t] = asset1_units[t-1]
                asset2_units[t] = asset2_units[t-1]
        elif position[t-1] == -1:
            current_cash -= annualized_short_interest_rate / 252 * np.abs(asset1_units[t-1]) * price1[t]
            if (z_score[t] <= exit_z) or (z_score[t] > entry_z + stop_loss_delta):
                signal[t] = 1
                position[t] = 0
                current_cash += asset2_units[t-1] * price2[t] * (1 - transaction_cost)
                current_cash += asset1_units[t-1] * price1[t] * (1 + transaction_cost)
                asset1_units[t] = 0
                asset2_units[t] = 0
            else:
                position[t] = -1
                asset1_units[t] = asset1_units[t-1]
                asset2_units[t] = asset2_units[t-1]
        cash_units[t] = current_cash
        portfolio_values[t] = current_cash + asset1_units[t] * price1[t] + asset2_units[t] * price2[t]
    
    return z_score, position, signal, asset1_units, asset2_units, cash_units, portfolio_values


def statistical_arbitrage_backtesting_armax_garchx(price1: np.ndarray,
                                      price2: np.ndarray,
                                      SPY: np.ndarray,
                                      VIX: np.ndarray,
                                      entry_z: float,
                                      exit_z: float,
                                      stop_loss_delta: float,
                                      transaction_cost: float = 0.0005,
                                      annualized_interest_rate: float = 0.05,
                                      annualized_short_interest_rate: float = 0.02,
                                      warming_period: int = 252
                                      ) -> tuple:
    spread = np.zeros_like(price1)
    z_score = np.zeros_like(spread)
    position = np.zeros_like(spread)
    signal = np.zeros_like(spread)

    spread[0:warming_period] = np.log(price1[0:warming_period]) - calculate_elasticity_ratio(price1[0:warming_period], price2[0:warming_period]) * np.log(price2[0:warming_period])
    z_score[0:warming_period] = [0] * warming_period

    current_cash = 1
    asset1_units = np.zeros_like(spread)
    asset2_units = np.zeros_like(spread)
    cash_units = np.zeros_like(spread)
    portfolio_values = np.zeros_like(spread)
    portfolio_values[0:warming_period] = [current_cash] * warming_period
    cash_units[0:warming_period] = [current_cash] * warming_period

    prev_mu = 0
    prev_sigma = 1

    for t in range(warming_period, len(spread)):
        elasticity_ratio = calculate_elasticity_ratio(price1[:t], price2[:t])
        spread[t] = np.log(price1[t]) - elasticity_ratio * np.log(price2[t])


        fitted_armax_garchx = fit_armax_garchx(ro.FloatVector(spread[:t]),
                                               ro.FloatVector(SPY[:t]),
                                               ro.FloatVector(VIX[:t]),
                                               )
        try:
            forecast_result = forecast_armax_garchx(fitted_armax_garchx,
                                                    ro.FloatVector(SPY[t:t+1]),
                                                    ro.FloatVector(VIX[t:t+1]),
                                                    )
            forecast_slot = forecast_result.slots['forecast']
            mu = np.array(forecast_slot.rx2('seriesFor'))[0][0]
            sigma = np.array(forecast_slot.rx2('sigmaFor'))[0][0]
            prev_mu = mu
            prev_sigma = sigma
        except:
            mu = prev_mu
            sigma = prev_sigma

        z_score[t] = (spread[t] - mu) / sigma
        current_cash *= (1 + annualized_interest_rate / 252)
        
        if position[t-1] == 0:
            if z_score[t] > entry_z:
                signal[t] = -1
                position[t] = -1
                dollar2 = current_cash
                dollar1 = dollar2 / elasticity_ratio
                unit2 = dollar2 / (price2[t] * (1 + transaction_cost))
                current_cash -= unit2 * price2[t] * (1 + transaction_cost)
                asset2_units[t] = unit2
                unit1 = dollar1 / (price1[t] * (1 - transaction_cost))
                current_cash += unit1 * price1[t] * (1 - transaction_cost)
                asset1_units[t] = -unit1
            elif z_score[t] < -entry_z:
                signal[t] = 1
                position[t] = 1
                dollar1 = current_cash
                dollar2 = dollar1 * elasticity_ratio
                unit1 = dollar1 / (price1[t] * (1 + transaction_cost))
                current_cash -= unit1 * price1[t] * (1 + transaction_cost)
                asset1_units[t] = unit1
                unit2 = dollar2 / (price2[t] * (1 - transaction_cost))
                current_cash += unit2 * price2[t] * (1 - transaction_cost)
                asset2_units[t] = -unit2
            else:
                position[t] = 0
        elif position[t-1] == 1:
            current_cash -= annualized_short_interest_rate / 252 * np.abs(asset2_units[t-1]) * price2[t]
            if (z_score[t] >= - exit_z) or (z_score[t] < -entry_z - stop_loss_delta):
                signal[t] = -1
                position[t] = 0
                current_cash += asset1_units[t-1] * price1[t] * (1 - transaction_cost)
                current_cash += asset2_units[t-1] * price2[t] * (1 + transaction_cost)
                asset1_units[t] = 0
                asset2_units[t] = 0
            else:
                position[t] = 1
                asset1_units[t] = asset1_units[t-1]
                asset2_units[t] = asset2_units[t-1]
        elif position[t-1] == -1:
            current_cash -= annualized_short_interest_rate / 252 * np.abs(asset1_units[t-1]) * price1[t]
            if (z_score[t] <= exit_z) or (z_score[t] > entry_z + stop_loss_delta):
                signal[t] = 1
                position[t] = 0
                current_cash += asset2_units[t-1] * price2[t] * (1 - transaction_cost)
                current_cash += asset1_units[t-1] * price1[t] * (1 + transaction_cost)
                asset1_units[t] = 0
                asset2_units[t] = 0
            else:
                position[t] = -1
                asset1_units[t] = asset1_units[t-1]
                asset2_units[t] = asset2_units[t-1]
        cash_units[t] = current_cash
        portfolio_values[t] = current_cash + asset1_units[t] * price1[t] + asset2_units[t] * price2[t]

    return z_score[warming_period:], position[warming_period:], signal[warming_period:], asset1_units[warming_period:], asset2_units[warming_period:], cash_units[warming_period:], portfolio_values[warming_period:]


def optimize_params(price1: np.ndarray,
                    price2: np.ndarray,
                    k: int,
                    bounds: tuple = ((1, 3), (0.5, 1.5), (0, 5)),
                    transaction_cost: float = 0.0005,
                    annualized_interest_rate: float = 0.05,
                    annualized_short_interest_rate: float = 0.02,
                    rolling_window: int = 252) -> tuple:
    def objective(params):
        entry_z, exit_z, stop_loss_delta = params
        sharpe_ratios = evaluate_z_score_parameters(
            k,
            price1,
            price2,
            entry_z,
            exit_z,
            stop_loss_delta,
            transaction_cost,
            annualized_interest_rate,
            annualized_short_interest_rate,
            rolling_window
        )
        return -np.mean(sharpe_ratios)
    
    result = differential_evolution(objective, bounds, disp = True, seed=42)
    return result.x

def evaluate_z_score_parameters(k: int,
                                price1: np.ndarray,
                                price2: np.ndarray,
                                entry_z: float,
                                exit_z: float,
                                stop_loss_delta: float,
                                transaction_cost: float = 0.0005,
                                annualized_interest_rate: float = 0.05,
                                annualized_short_interest_rate: float = 0.02,
                                rolling_window: int = 252) -> np.ndarray:
    sharpe_ratios = []
    fold_size = len(price1) // k
    z_score, position, signal, asset1_units, asset2_units, cash_units, portfolio_values = statistical_arbitrage_backtesting(
            price1,
            price2,
            entry_z,
            exit_z,
            stop_loss_delta,
            transaction_cost,
            annualized_interest_rate,
            annualized_short_interest_rate,
            rolling_window
        )
    for i in range(k):
        performance_metrics = calculate_performance_metrics(position[i*fold_size:(i+1)*fold_size], signal[i*fold_size:(i+1)*fold_size], portfolio_values[i*fold_size:(i+1)*fold_size])
        sharpe_ratios.append(performance_metrics['Sharpe Ratio'])
    return np.array(sharpe_ratios)

def statistical_arbitrage_evaluation(price1: np.ndarray,
                                     price2: np.ndarray,
                                     elasticity_ratio: float,
                                     mu: float,
                                     sigma: float,
                                     entry_z: float,
                                     exit_z: float,
                                     stop_loss_delta: float,
                                     transaction_cost: float = 0.0005,
                                     annualized_interest_rate: float = 0.05,
                                     annualized_short_interest_rate: float = 0.02) -> tuple:

    spread = np.log(price1) - elasticity_ratio * np.log(price2)
    z_score = (spread - mu) / sigma
    position = np.zeros_like(spread)
    signal = np.zeros_like(spread)

    current_cash = 1
    asset1_units = np.zeros_like(spread)
    asset2_units = np.zeros_like(spread)
    cash_units = np.zeros_like(spread)
    portfolio_values = np.zeros_like(spread)
    
    for t in range(len(spread)):
        current_cash *= (1 + annualized_interest_rate / 252) 
        if position[t-1] == 0:
            if z_score[t] > entry_z:
                signal[t] = -1
                position[t] = -1
                dollar2 = current_cash
                dollar1 = dollar2 / elasticity_ratio
                unit2 = dollar2 / (price2[t] * (1 + transaction_cost))
                current_cash -= unit2 * price2[t] * (1 + transaction_cost)
                asset2_units[t] = unit2
                unit1 = dollar1 / (price1[t] * (1 - transaction_cost))
                current_cash += unit1 * price1[t] * (1 - transaction_cost)
                asset1_units[t] = -unit1
            elif z_score[t] < -entry_z:
                signal[t] = 1
                position[t] = 1
                dollar1 = current_cash
                dollar2 = dollar1 * elasticity_ratio
                unit1 = dollar1 / (price1[t] * (1 + transaction_cost))
                current_cash -= unit1 * price1[t] * (1 + transaction_cost)
                asset1_units[t] = unit1
                unit2 = dollar2 / (price2[t] * (1 - transaction_cost))
                current_cash += unit2 * price2[t] * (1 - transaction_cost)
                asset2_units[t] = -unit2
            else:
                position[t] = 0
        elif position[t-1] == 1:
            current_cash -= annualized_short_interest_rate / 252 * np.abs(asset2_units[t-1]) * price2[t]
            if (z_score[t] >= -exit_z) or (z_score[t] < entry_z - stop_loss_delta):
                signal[t] = -1
                position[t] = 0
                current_cash += asset1_units[t-1] * price1[t] * (1 - transaction_cost)
                current_cash += asset2_units[t-1] * price2[t] * (1 + transaction_cost)
                asset1_units[t] = 0
                asset2_units[t] = 0
            else:
                position[t] = 1
                asset1_units[t] = asset1_units[t-1]
                asset2_units[t] = asset2_units[t-1]
        elif position[t-1] == -1:
            current_cash -= annualized_short_interest_rate / 252 * np.abs(asset1_units[t-1]) * price1[t]
            if (z_score[t] <= exit_z) or (z_score[t] > entry_z + stop_loss_delta):
                signal[t] = 1
                position[t] = 0
                current_cash += asset2_units[t-1] * price2[t] * (1 - transaction_cost)
                current_cash += asset1_units[t-1] * price1[t] * (1 + transaction_cost)
                asset1_units[t] = 0
                asset2_units[t] = 0
            else:
                position[t] = -1
                asset1_units[t] = asset1_units[t-1]
                asset2_units[t] = asset2_units[t-1]
        cash_units[t] = current_cash
        portfolio_values[t] = current_cash + asset1_units[t] * price1[t] + asset2_units[t] * price2[t]
    
    return z_score, position, signal, asset1_units, asset2_units, cash_units, portfolio_values


def statistical_arbitrage_evaluation_armax_garchx(price1: np.ndarray,
                                      price2: np.ndarray,
                                      SPY: np.ndarray,
                                      VIX: np.ndarray,
                                      elasticity_ratio: float,
                                      entry_z: float,
                                      exit_z: float,
                                      stop_loss_delta: float,
                                      fitted_armax_garchx,
                                      transaction_cost: float = 0.0005,
                                      annualized_interest_rate: float = 0.05,
                                      annualized_short_interest_rate: float = 0.02,
                                      ) -> tuple:
    spread = np.zeros_like(price1)
    z_score = np.zeros_like(spread)
    position = np.zeros_like(spread)
    signal = np.zeros_like(spread)

    current_cash = 1
    asset1_units = np.zeros_like(spread)
    asset2_units = np.zeros_like(spread)
    cash_units = np.zeros_like(spread)
    portfolio_values = np.zeros_like(spread)
    cash_units[0] = current_cash
    portfolio_values[0] = current_cash

    prev_mu = 0
    prev_sigma = 1

    for t in range(1, len(spread)):
        spread[t] = np.log(price1[t]) - elasticity_ratio * np.log(price2[t])

        try:
            forecast_result = forecast_armax_garchx(fitted_armax_garchx,
                                                    ro.FloatVector(SPY[t:t+1]),
                                                    ro.FloatVector(VIX[t:t+1]),
                                                    )
            forecast_slot = forecast_result.slots['forecast']
            mu = np.array(forecast_slot.rx2('seriesFor'))[0][0]
            sigma = np.array(forecast_slot.rx2('sigmaFor'))[0][0]
            prev_mu = mu
            prev_sigma = sigma
        except:
            mu = prev_mu
            sigma = prev_sigma

        z_score[t] = (spread[t] - mu) / sigma
        current_cash *= (1 + annualized_interest_rate / 252)
        
        if position[t-1] == 0:
            if z_score[t] > entry_z:
                signal[t] = -1
                position[t] = -1
                dollar2 = current_cash
                dollar1 = dollar2 / elasticity_ratio
                unit2 = dollar2 / (price2[t] * (1 + transaction_cost))
                current_cash -= unit2 * price2[t] * (1 + transaction_cost)
                asset2_units[t] = unit2
                unit1 = dollar1 / (price1[t] * (1 - transaction_cost))
                current_cash += unit1 * price1[t] * (1 - transaction_cost)
                asset1_units[t] = -unit1
            elif z_score[t] < -entry_z:
                signal[t] = 1
                position[t] = 1
                dollar1 = current_cash
                dollar2 = dollar1 * elasticity_ratio
                unit1 = dollar1 / (price1[t] * (1 + transaction_cost))
                current_cash -= unit1 * price1[t] * (1 + transaction_cost)
                asset1_units[t] = unit1
                unit2 = dollar2 / (price2[t] * (1 - transaction_cost))
                current_cash += unit2 * price2[t] * (1 - transaction_cost)
                asset2_units[t] = -unit2
            else:
                position[t] = 0
        elif position[t-1] == 1:
            current_cash -= annualized_short_interest_rate / 252 * np.abs(asset2_units[t-1]) * price2[t]
            if (z_score[t] >= - exit_z) or (z_score[t] < -entry_z - stop_loss_delta):
                signal[t] = -1
                position[t] = 0
                current_cash += asset1_units[t-1] * price1[t] * (1 - transaction_cost)
                current_cash += asset2_units[t-1] * price2[t] * (1 + transaction_cost)
                asset1_units[t] = 0
                asset2_units[t] = 0
            else:
                position[t] = 1
                asset1_units[t] = asset1_units[t-1]
                asset2_units[t] = asset2_units[t-1]
        elif position[t-1] == -1:
            current_cash -= annualized_short_interest_rate / 252 * np.abs(asset1_units[t-1]) * price1[t]
            if (z_score[t] <= exit_z) or (z_score[t] > entry_z + stop_loss_delta):
                signal[t] = 1
                position[t] = 0
                current_cash += asset2_units[t-1] * price2[t] * (1 - transaction_cost)
                current_cash += asset1_units[t-1] * price1[t] * (1 + transaction_cost)
                asset1_units[t] = 0
                asset2_units[t] = 0
            else:
                position[t] = -1
                asset1_units[t] = asset1_units[t-1]
                asset2_units[t] = asset2_units[t-1]
        cash_units[t] = current_cash
        portfolio_values[t] = current_cash + asset1_units[t] * price1[t] + asset2_units[t] * price2[t]

    return z_score, position, signal, asset1_units, asset2_units, cash_units, portfolio_values


def fit_armax_garchx_model_R(spread: np.ndarray,
                             SPY: np.ndarray,
                                VIX: np.ndarray):
    convergence_code = 1
    i = len(spread) - 1
    while convergence_code != 0:
        fitted_model = fit_armax_garchx(ro.FloatVector(spread[:i]),
                                        ro.FloatVector(SPY[:i]),
                                        ro.FloatVector(VIX[:i]),
                                        )
        convergence_code = fitted_model.slots['fit'].rx2('convergence')[0]
        i -= 1
    return fitted_model


def calculate_performance_metrics(position: np.ndarray, signal: np.ndarray, portfolio_values: np.ndarray) -> dict:
    real_returns = np.diff(portfolio_values) / portfolio_values[:-1]
    total_return = portfolio_values[-1] / portfolio_values[0] - 1
    trading_days = len(real_returns)
    annualized_return = (1 + total_return) ** (252 / trading_days) - 1
    annualized_volatility = np.std(real_returns) * np.sqrt(252)
    sharpe_ratio = annualized_return / \
        annualized_volatility if annualized_volatility != 0 else -np.inf
    rolling_max = np.maximum.accumulate(portfolio_values)
    drawdown = (portfolio_values - rolling_max) / rolling_max
    drawdown = np.nan_to_num(drawdown, nan=0.0)
    max_drawdown = drawdown.min()

    num_of_wins = 0
    num_of_trades = 0
    entry_value = 0.0
    in_position = False
    
    for t in range(1, len(position)):
        if position[t] != 0 and not in_position:
            entry_value = portfolio_values[t - 1]
            in_position = True
        elif position[t] == 0 and in_position:
            exit_value = portfolio_values[t]
            num_of_trades += 1
            if exit_value > entry_value:
                num_of_wins += 1
            in_position = False
   
    win_rate = num_of_wins / num_of_trades if num_of_trades > 0 else np.nan
    avg_holding_period = np.sum(np.abs(position)) / num_of_trades if num_of_trades > 0 else 0
    return {
        'Total Return': total_return,
        'Annualized Return': annualized_return,
        'Annualized Volatility': annualized_volatility,
        'Sharpe Ratio': sharpe_ratio,
        'Max Drawdown': max_drawdown,
        'Number of Trades': num_of_trades,
        'Win Rate': win_rate,
        'Average Holding Period (days)': avg_holding_period,
    }

def plot_portfolio_performance(z_score: np.ndarray,
                               position: np.ndarray,
                               signal: np.ndarray,
                               portfolio_values: np.ndarray,
                               warmup: int = 30):
    
    fig, axs = plt.subplots(3, 2, figsize=(14, 18))
    
    axs[0, 0].set_title('Cumulative Portfolio Value')
    axs[0, 0].plot(portfolio_values, label='Portfolio Value')
    axs[0, 0].set_ylabel('Portfolio Value')
    axs[0, 0].set_xlabel('Time')
    axs[0, 0].legend()
    axs[0, 0].grid()
    
    axs[0, 1].set_title('Drawdown Over Time')
    rolling_max = np.maximum.accumulate(portfolio_values)
    drawdown = (portfolio_values - rolling_max) / rolling_max
    axs[0, 1].plot(drawdown, label='Drawdown', color='red')
    axs[0, 1].set_ylabel('Drawdown')
    axs[0, 1].set_xlabel('Time')
    axs[0, 1].legend()
    axs[0, 1].grid()
    
    axs[1, 0].set_title('Trade signals and Z-Score')
    axs[1, 0].plot(signal, label='Signal')
    axs[1, 0].plot(z_score, label='Z-Score')
    axs[1, 0].set_ylabel('Z-Score / Signal')
    axs[1, 0].set_xlabel('Time')
    axs[1, 0].legend()
    axs[1, 0].grid()
    
    axs[1, 1].set_title('Position Over Time')
    axs[1, 1].plot(position, label='Position')
    axs[1, 1].set_ylabel('Position')
    axs[1, 1].set_xlabel('Time')
    axs[1, 1].legend()
    axs[1, 1].grid()
    
    axs[2, 0].set_title('Daily Returns')
    daily_returns = np.nan_to_num(np.diff(portfolio_values) / portfolio_values[:-1])
    daily_returns = daily_returns[np.abs(daily_returns) < np.std(daily_returns) * 3]
    axs[2, 0].hist(daily_returns, bins=100)
    daily_returns = daily_returns[np.abs(daily_returns) > 0.001]
    axs[2, 0].hist(daily_returns, bins=100)
    axs[2, 0].set_ylabel('Frequency')
    axs[2,0].set_yscale('log')
    axs[2, 0].set_xlabel('Daily Returns')
    axs[2, 0].grid()
    
    axs[2, 1].set_title('Expanding Sharpe Ratio')
    
    expanding_sharpe_ratio = np.zeros(len(portfolio_values))
    for t in range(warmup + 1, len(portfolio_values)):
        portfolio_values_t = portfolio_values[:t]
        return_t = portfolio_values[t] / portfolio_values[0] - 1
        annualized_return = (1 + return_t) ** (252 / t) - 1
        annualized_volatility = np.std(np.nan_to_num(np.diff(portfolio_values_t) / portfolio_values_t[:-1])) * np.sqrt(252)
        if annualized_volatility != 0:
            expanding_sharpe_ratio[t] = annualized_return / annualized_volatility
        else:
            expanding_sharpe_ratio[t] = 0.0
       
       
    
    axs[2, 1].plot(expanding_sharpe_ratio, label='Expanding Sharpe Ratio')
    axs[2, 1].set_ylabel('Expanding Sharpe Ratio')
    axs[2, 1].set_xlabel('Time')
    axs[2, 1].legend()
    axs[2, 1].grid()
    
    
def print_performance_metrics(metrics: dict):
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")