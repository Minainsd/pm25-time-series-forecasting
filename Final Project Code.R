# ============================================================
# TIME SERIES FINAL PROJECT — FULL WORKFLOW (Aligned to Rubric)
# Dataset: Illinois 2023–2025 Daily PM2.5 (single best site)
# Models: Regression, ARMA, ETS (+ optional Regression w/ ARMA errors)
# ============================================================

rm(list = ls())

library(tidyverse)
library(lubridate)
library(janitor)
library(skimr)
library(glue)
library(forecast)
library(tseries)
  
############ data loading ###############
file_list <- c(
  "C:/Users/zyh/Desktop/time_series_final_project/Illinois2023PM2.5.csv",
  "C:/Users/zyh/Desktop/time_series_final_project/Illinois2024PM2.5.csv",
  "C:/Users/zyh/Desktop/time_series_final_project/Illinois2025PM2.5.csv"
)

pm_raw <- file_list %>%
  lapply(read_csv, show_col_types = FALSE) %>%
  bind_rows()

pm <- pm_raw %>% clean_names()

############ Data Overview ################
glimpse(pm)

cat("Rows:", nrow(pm), "\n")
cat("Columns:", ncol(pm), "\n")

# Column dictionary (name + type)
col_dict <- tibble(
  column = names(pm),
  type   = map_chr(pm, ~ class(.x)[1])
)
print(col_dict)

# summary table (great for the report)
skim(pm)

##Keep only relevant fields for time-series forecasting
pm <- pm %>%
  mutate(date = as.Date(date, format = "%m/%d/%Y")) %>%
  transmute(
    date = date,
    year = year(date),
    pm25 = as.numeric(daily_mean_pm2_5_concentration),
    units = units,
    aqi = as.numeric(daily_aqi_value),
    site_id = as.character(site_id),
    local_site_name = as.character(local_site_name),
    county = as.character(county),
    site_latitude = as.numeric(site_latitude),
    site_longitude = as.numeric(site_longitude),
    daily_obs_count = as.numeric(daily_obs_count),
    percent_complete = as.numeric(percent_complete)
  )

# check include all data from 2023 to 2025
cat("Date range in full dataset:",
    as.character(min(pm$date)), "to", as.character(max(pm$date)), "\n")
cat("Years in full dataset:",
    paste(sort(unique(pm$year)), collapse = ", "), "\n")

## missing data check
missing_summary <- pm %>%
  summarise(
    n_rows = n(),
    pm25_missing = sum(is.na(pm25)),
    aqi_missing  = sum(is.na(aqi)),
    unique_sites = n_distinct(site_id)
  )
print(missing_summary)


## result: no missing 

## duplicate check 
dup_check <- pm %>%
  count(site_id, date) %>%
  filter(n > 1)
print(dup_check)


# If duplicates exist, keep the first (or average them).
# Here: average duplicates safely:
pm <- pm %>%
  group_by(site_id, date) %>%
  summarise(
    year = first(year),
    pm25 = mean(pm25, na.rm = TRUE),
    aqi  = mean(aqi,  na.rm = TRUE),
    units = first(units),
    local_site_name = first(local_site_name),
    county = first(county),
    site_latitude = first(site_latitude),
    site_longitude = first(site_longitude),
    daily_obs_count = mean(daily_obs_count, na.rm = TRUE),
    percent_complete = mean(percent_complete, na.rm = TRUE),
    .groups = "drop"
  )


##  pick the most complete single monitoring site
site_completeness <- pm %>%
  group_by(site_id, local_site_name, county) %>%
  summarise(
    n_days_present = n_distinct(date),
    pm25_missing_days = sum(is.na(pm25)),
    pm25_nonmissing_days = sum(!is.na(pm25)),
    .groups = "drop"
  ) %>%
  arrange(desc(pm25_nonmissing_days), desc(n_days_present))

print(site_completeness)

best_site_id <- site_completeness$site_id[1]
cat("Selected best site_id:", best_site_id, "\n")

pm_site <- pm %>%
  filter(site_id == best_site_id) %>%
  arrange(date)

############## summary of data #################

cat("Final rows:", nrow(pm_site), "\n")
cat("Date range:", 
    as.character(min(pm_site$date)), 
    "to", 
    as.character(max(pm_site$date)), 
    "\n")
cat("Years covered:", paste(sort(unique(pm_site$year)), collapse = ", "), "\n")
cat("Missing pm25 before interp:", sum(is.na(pm_site$pm25)), "\n")

## save cleaned data
write_csv(pm_site, "C:/Users/zyh/Desktop/time_series_final_project/cleaned_pm25_best_site_2023_2025.csv")



############  Models Building ####################

pm_site$date <- as.Date(pm_site$date)

y <- ts(pm_site$pm25)

# ---- Time plot ----
plot(pm_site$date, pm_site$pm25, type = "l",
     main = "Daily PM2.5 — Selected Site",
     xlab = "Date", ylab = "PM2.5")

ggplot(pm_site, aes(x = date, y = pm25)) +
  geom_line() +
  facet_wrap(~ year, ncol = 1, scales = "free_x") +
  labs(title = "Daily PM2.5 by Year", x = "Date", y = "PM2.5")

# ---- ACF / PACF ----
Acf(y, main = "ACF: PM2.5")
Pacf(y, main = "PACF: PM2.5")

# ---- Stationarity tests ----
adf_res  <- adf.test(y)
kpss_res <- kpss.test(y)
# The ADF and KPSS tests provide mixed evidence on stationarity.
# Therefore, we proceed with caution and compare forecasting models empirically.

# automatic ARIMA check on training data
mod_arima_auto <- auto.arima(train, seasonal = FALSE)
summary(mod_arima_auto)

plot(diff(y), type = "l",
     main = "First Difference of PM2.5",
     xlab = "Time", ylab = "Differenced PM2.5")
Acf(diff(y), main = "ACF: First Difference")
Pacf(diff(y), main = "PACF: First Difference")

print(adf_res)
print(kpss_res)
## result:No need for differencing -- ARMA

# variance check + Box-Cox suggestion
lambda <- BoxCox.lambda(y)
cat("Suggested Box-Cox lambda:", lambda, "\n")

###### Train / Test split (last 20% as test) ################
n <- length(y)
h <- ceiling(0.2 * n)

train <- head(y, n - h)
test  <- tail(y, h)

cat("Train length:", length(train), "\n")
cat("Test length :", length(test), "\n")
cat("Forecast horizon h:", h, "\n")

#  baseline Model (naive)
fc_naive <- naive(train, h = h)
acc_naive <- accuracy(fc_naive, test)

fc_mean <- meanf(train, h = h)
acc_mean <- accuracy(fc_mean, test)

# ============================================================
# MODEL 1: Regression (time index)
# ============================================================
##### non box-cox
# Create time index for regression
# Simple trend regression (time index only)
mod_reg <- tslm(train ~ trend)
summary(mod_reg)

fc_reg <- forecast(mod_reg, h = h)
acc_reg <- accuracy(fc_reg, test)

# Plot
autoplot(fc_reg) + autolayer(test, series = "Test") +
  ggtitle("Regression Forecast vs Test")

#### box-cox
train_bc <- BoxCox(train, lambda)
mod_reg_bc <- tslm(train_bc ~ trend)
fc_reg_bc_raw <- forecast(mod_reg_bc, h = h)

fc_reg_bc <- fc_reg_bc_raw
fc_reg_bc$mean  <- InvBoxCox(fc_reg_bc_raw$mean,  lambda)
fc_reg_bc$lower <- InvBoxCox(fc_reg_bc_raw$lower, lambda)
fc_reg_bc$upper <- InvBoxCox(fc_reg_bc_raw$upper, lambda)

acc_reg_bc <- accuracy(fc_reg_bc, test)
autoplot(fc_reg_bc) + autolayer(test, series = "Test") +
  ggtitle("Regression Forecast vs Test with Box-cox")

# ============================================================
# MODEL 2: ARMA (ARIMA with d = 0)
# ============================================================

# Let auto.arima pick p and q, forcing d=0 (stationary)
## non box-cox
mod_arma <- auto.arima(train, d = 0, stationary = TRUE, seasonal = FALSE)
summary(mod_arma)

fc_arma <- forecast(mod_arma, h = h)
acc_arma <- accuracy(fc_arma, test)

# Diagnostics (important for report)
checkresiduals(mod_arma)

# Plot
autoplot(fc_arma) + autolayer(test, series = "Test") +
  ggtitle("ARMA Forecast vs Test")

## with box-cox
mod_arma_bc <- auto.arima(train,
                          lambda = lambda,
                          biasadj = TRUE,
                          d = 0,
                          stationary = TRUE,
                          seasonal = FALSE)
fc_arma_bc  <- forecast(mod_arma_bc, h = h)
acc_arma_bc <- accuracy(fc_arma_bc, test)

# Diagnostics (important for report)
checkresiduals(mod_arma_bc)

# Plot
autoplot(fc_arma_bc) + autolayer(test, series = "Test") +
  ggtitle("ARMA Forecast vs Test with box-cox")

# ============================================================
# MODEL 3: Exponential Smoothing (ETS)
# ============================================================
### non box-cox
mod_ets <- ets(train)
summary(mod_ets)

fc_ets <- forecast(mod_ets, h = h)
acc_ets <- accuracy(fc_ets, test)

# Diagnostics
checkresiduals(mod_ets)

# Plot
autoplot(fc_ets) + autolayer(test, series = "Test") +
  ggtitle("ETS Forecast vs Test")

### with box-cox
mod_ets_bc <- ets(train, lambda = lambda)
fc_ets_bc  <- forecast(mod_ets_bc, h = h)
acc_ets_bc <- accuracy(fc_ets_bc, test)


# Diagnostics
checkresiduals(mod_ets_bc)

# Plot
autoplot(fc_ets_bc) + autolayer(test, series = "Test") +
  ggtitle("ETS Forecast vs Test with box-cox")

# ============================================================
# Compare Accuracy (RMSE / MAE are most common)
# ============================================================


acc_table <- rbind(
  Naive              = acc_naive["Test set", c("RMSE","MAE","MAPE")],
  Mean               = acc_mean["Test set",  c("RMSE","MAE","MAPE")],
  
  Regression         = acc_reg["Test set",   c("RMSE","MAE","MAPE")],
  Regression_BoxCox  = acc_reg_bc["Test set", c("RMSE","MAE","MAPE")],
  
  ARMA               = acc_arma["Test set",  c("RMSE","MAE","MAPE")],
  ARMA_BoxCox        = acc_arma_bc["Test set", c("RMSE","MAE","MAPE")],
  
  ETS                = acc_ets["Test set",   c("RMSE","MAE","MAPE")],
  ETS_BoxCox         = acc_ets_bc["Test set", c("RMSE","MAE","MAPE")]
)

print(round(acc_table, 4))

# Find best model by RMSE
best_rmse_model <- rownames(acc_table)[which.min(acc_table[, "RMSE"])]
cat("Best model by RMSE:", best_rmse_model, "\n")

# Find best model by MAE
best_mae_model <- rownames(acc_table)[which.min(acc_table[, "MAE"])]
cat("Best model by MAE:", best_mae_model, "\n")


# -------------------------------
# 8) FINAL FIT ON FULL DATA + 30-DAY FORECAST
# -------------------------------
h_final <- 30

final_choice <- best_rmse_model 
cat("Final selected model:", final_choice, "\n")

if (final_choice == "Naive") {
  final_fc <- naive(y, h = h_final)
  
} else if (final_choice == "Mean") {
  final_fc <- meanf(y, h = h_final)
  
} else if (final_choice == "Regression") {
  final_mod <- tslm(y ~ trend)
  final_fc  <- forecast(final_mod, h = h_final)
  
} else if (final_choice == "Regression_BoxCox") {
  y_bc <- BoxCox(y, lambda)
  final_mod_bc <- tslm(y_bc ~ trend)
  fc_bc_raw <- forecast(final_mod_bc, h = h_final)
  final_fc <- fc_bc_raw
  final_fc$mean  <- InvBoxCox(fc_bc_raw$mean,  lambda)
  final_fc$lower <- InvBoxCox(fc_bc_raw$lower, lambda)
  final_fc$upper <- InvBoxCox(fc_bc_raw$upper, lambda)
  
} else if (final_choice == "ARMA") {
  final_mod <- auto.arima(y, d = 0, stationary = TRUE, seasonal = FALSE)
  final_fc  <- forecast(final_mod, h = h_final)
  
} else if (final_choice == "ARMA_BoxCox") {
  final_mod <- auto.arima(y,
                          lambda = lambda,
                          biasadj = TRUE,
                          d = 0,
                          stationary = TRUE,
                          seasonal = FALSE)
  final_fc  <- forecast(final_mod, h = h_final)
  
} else if (final_choice == "ETS") {
  final_mod <- ets(y)
  final_fc  <- forecast(final_mod, h = h_final)
  
} else if (final_choice == "ETS_BoxCox") {
  final_mod <- ets(y, lambda = lambda)
  final_fc  <- forecast(final_mod, h = h_final)
  
} else {
  # fallback
  final_fc <- forecast(auto.arima(y), h = h_final)
}

autoplot(final_fc) + ggtitle(paste("Final", h_final, "Day Forecast —", final_choice))

# final_choice <- best_rmse_model   # recommended: choose by RMSE
# cat("Final selected model:", final_choice, "\n")

mod_arima_auto <- auto.arima(train, seasonal = FALSE)
summary(mod_arima_auto)
