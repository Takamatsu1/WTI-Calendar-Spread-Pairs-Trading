library(rugarch)

fit_armax_garchx_model <- function(y, SPY, VIX, arima_order = c(1,0), garch_order = c(1,1)) {
 spec <- ugarchspec(
  variance.model = list(model = "sGARCH", garchOrder = garch_order, external.regressors = as.matrix(VIX)),
  mean.model = list(armaOrder = arima_order, include.mean = TRUE, external.regressors = as.matrix(SPY)),
  distribution.model = "norm"
)
fit_ful <- ugarchfit(spec = spec, data = y)
return(fit_ful)
}



forecast_armax_garchx <- function(fit_model, SPY_forecast, VIX_forecast) {
    forecast <- ugarchforecast(fit_model, n.ahead = 1, external.forecasts = list(mregfor = SPY_forecast, vregfor = VIX_forecast))
    return(forecast)
}