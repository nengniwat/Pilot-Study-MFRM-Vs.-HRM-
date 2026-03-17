# Model:  Many-Facet Rasch Model 



#install.packages(c("ordinal", "lme4", "ggplot2", "dplyr", "tidyr"),
#                 repos = "https://cloud.r-project.org")

library(ordinal)
library(lme4)
library(ggplot2)
library(dplyr)
library(tidyr)


# 1.  LOAD DATA

DATA_FILE <- "student writing.csv"

cat("Loading data from:", DATA_FILE, "\n")
df <- read.csv(DATA_FILE)

# Normalize short column names
rename_map <- c(student = "student_id", item = "item_id", rater = "rater_id")
for (old in names(rename_map)) {
  if (old %in% names(df) && !rename_map[old] %in% names(df))
    names(df)[names(df) == old] <- rename_map[old]
}

# Verify required columns
required_cols <- c("student_id", "rater_id", "item_id", "score")
missing_cols  <- setdiff(required_cols, names(df))
if (length(missing_cols) > 0)
  stop(paste("Missing columns:", paste(missing_cols, collapse = ", ")))

# Re-index to consecutive integers
df$student_id <- as.integer(factor(df$student_id))
df$item_id    <- as.integer(factor(df$item_id))
df$rater_id   <- as.integer(factor(df$rater_id))

N <- length(unique(df$student_id))
J <- length(unique(df$item_id))
R <- length(unique(df$rater_id))
K <- max(df$score)

cat(sprintf("  Students (N) = %d\n", N))
cat(sprintf("  Criteria (J) = %d\n", J))
cat(sprintf("  Raters   (R) = %d\n", R))
cat(sprintf("  Categories K = %d\n\n", K))

item_labels <- paste0("Item_", seq_len(J))

# Prepare modelling data frame
mdf <- df %>%
  mutate(
    score   = factor(score, levels = seq_len(K), ordered = TRUE),
    item    = factor(item_id,    levels = seq_len(J)),
    rater   = factor(rater_id,   levels = seq_len(R)),
    student = factor(student_id, levels = seq_len(N))
  )


# 2.  DESCRIPTIVE STATISTICS

cat("====================================================\n")
cat("  DESCRIPTIVE STATISTICS\n")
cat("====================================================\n\n")

cat("Score frequency (all raters combined):\n")
print(table(df$score, dnn = "score"))

cat("\nMean score by rater:\n")
for (r in seq_len(R)) {
  scores_r <- df$score[df$rater_id == r]
  cat(sprintf("  Rater %d : mean = %.3f   SD = %.3f   n = %d\n",
              r, mean(scores_r), sd(scores_r), length(scores_r)))
}

cat("\nMean score by rubric criterion:\n")
for (j in seq_len(J)) {
  scores_j <- df$score[df$item_id == j]
  cat(sprintf("  %s : mean = %.3f   SD = %.3f\n",
              item_labels[j], mean(scores_j), sd(scores_j)))
}

cat("\nInter-rater agreement:\n")
for (r1 in seq_len(R - 1)) {
  for (r2 in (r1 + 1):R) {
    v1   <- df$score[df$rater_id == r1]
    v2   <- df$score[df$rater_id == r2]
    # match by student and item
    d12  <- merge(
      df[df$rater_id == r1, c("student_id","item_id","score")],
      df[df$rater_id == r2, c("student_id","item_id","score")],
      by = c("student_id","item_id"), suffixes = c("_r1","_r2")
    )
    dv   <- abs(d12$score_r1 - d12$score_r2)
    cat(sprintf("  Rater %d vs Rater %d : exact = %.1f%%  within-1 = %.1f%%\n",
                r1, r2,
                mean(dv == 0) * 100,
                mean(dv <= 1) * 100))
  }
}


# -----------------------------------------------------------------------------
# 3.  FIT MFRM AS CUMULATIVE MIXED MODEL (clmm)
cat("\n====================================================\n")
cat("  FITTING MFRM (ordinal::clmm)\n")
cat("====================================================\n\n")

# Apply sum-to-zero contrasts for identification
contrasts(mdf$item)  <- contr.sum(J)
contrasts(mdf$rater) <- contr.sum(R)

t0 <- proc.time()

mod_mfrm <- clmm(
  score ~ item + rater + (1 | student),
  data    = mdf,
  link    = "logit",
  Hess    = TRUE,
  nAGQ    = 10       # 10-point adaptive Gauss-Hermite quadrature
)

elapsed <- (proc.time() - t0)["elapsed"]
cat(sprintf("Model fitted in %.1f seconds.\n\n", elapsed))
cat("Model summary:\n")
print(summary(mod_mfrm))



# 4.  EXTRACT PARAMETERS

## Score thresholds (tau_k)
tau_est <- mod_mfrm$alpha          # named vector of K-1 thresholds
tau_se  <- sqrt(diag(mod_mfrm$vcov))[seq_along(tau_est)]

## Fixed effects (item difficulty + rater severity)
fe      <- coef(summary(mod_mfrm))
# Remove threshold rows — keep only item and rater rows
fe_main <- fe[grep("^item|^rater", rownames(fe)), , drop = FALSE]

## Item difficulty (beta_j)
item_rows  <- grep("^item",  rownames(fe_main))
beta_est_c <- fe_main[item_rows, "Estimate"]   # contrast-coded (J-1 values)
beta_se_c  <- fe_main[item_rows, "Std. Error"]

# Recover all J values from sum-to-zero constraint
beta_est <- c(beta_est_c, -sum(beta_est_c))
beta_se  <- c(beta_se_c,   sqrt(sum(beta_se_c^2)))  # approx SE for last

## Rater severity (phi_r)
rater_rows <- grep("^rater", rownames(fe_main))
phi_est_c  <- fe_main[rater_rows, "Estimate"]
phi_se_c   <- fe_main[rater_rows, "Std. Error"]

phi_est <- c(phi_est_c, -sum(phi_est_c))
phi_se  <- c(phi_se_c,   sqrt(sum(phi_se_c^2)))

## Student ability variance
sigma2 <- mod_mfrm$ST$student^2    # random intercept variance
sigma  <- sqrt(sigma2)
cat(sprintf("\nStudent ability SD (sigma) = %.3f\n", sigma))


# 5.  RESULTS SUMMARY
cat("\n====================================================\n")
cat("  PARAMETER ESTIMATES\n")
cat("====================================================\n\n")

## Score thresholds
cat("[Score Thresholds — tau (logit scale)]\n")
cat(sprintf("  %-12s  %8s  %8s\n", "Threshold", "Est", "SE"))
for (k in seq_along(tau_est)) {
  cat(sprintf("  tau_%-8d  %8.3f  %8.3f\n", k, tau_est[k], tau_se[k]))
}

## Item difficulty
cat("\n[Item Difficulty — beta (logit; higher = harder criterion)]\n")
cat(sprintf("  %-26s  %8s  %8s\n", "Criterion", "Est", "SE"))
for (j in seq_along(beta_est)) {
  cat(sprintf("  %-26s  %8.3f  %8.3f\n", item_labels[j], beta_est[j], beta_se[j]))
}

## Rater severity
cat("\n[Rater Severity — phi (logit; positive = more severe)]\n")
cat(sprintf("  %-10s  %8s  %8s  %-22s\n", "Rater", "Est", "SE", "Interpretation"))
for (r in seq_along(phi_est)) {
  interp <- ifelse(phi_est[r] >  0.3, "Severe",
             ifelse(phi_est[r] < -0.3, "Lenient", "Near-neutral"))
  cat(sprintf("  Rater %-5d  %8.3f  %8.3f  %-22s\n",
              r, phi_est[r], phi_se[r], interp))
}

## Person ability
cat(sprintf("\n[Student Ability — random intercept]\n"))
cat(sprintf("  Variance sigma^2 = %.3f\n", sigma2))
cat(sprintf("  SD       sigma   = %.3f\n", sigma))

# 6.  STUDENT ABILITY ESTIMATES (BLUP / conditional modes)
cat("\n====================================================\n")
cat("  STUDENT ABILITY ESTIMATES (BLUP)\n")
cat("====================================================\n\n")

ranef_student <- ranef(mod_mfrm)$student
theta_mfrm    <- data.frame(
  student_id = as.integer(rownames(ranef_student)),
  theta_mean = ranef_student[, 1]
)
theta_mfrm <- theta_mfrm %>% arrange(student_id)

cat(sprintf("  Mean theta = %.3f  (SD = %.3f)\n",
            mean(theta_mfrm$theta_mean), sd(theta_mfrm$theta_mean)))
cat(sprintf("  Range: %.3f  to  %.3f\n",
            min(theta_mfrm$theta_mean), max(theta_mfrm$theta_mean)))

write.csv(theta_mfrm, "MFRM_ability_estimates.csv", row.names = FALSE)
cat("  Saved: MFRM_ability_estimates.csv\n")


# 7.  MODEL FIT — LOG-LIKELIHOOD, AIC, BIC, R-SQUARED
cat("\n====================================================\n")
cat("  MODEL FIT\n")
cat("====================================================\n\n")

cat(sprintf("  Log-likelihood = %.2f\n", logLik(mod_mfrm)[1]))
cat(sprintf("  AIC            = %.2f\n", AIC(mod_mfrm)))
cat(sprintf("  BIC            = %.2f\n", BIC(mod_mfrm)))

# Build model matrix for fixed effects only 
mm_fe    <- model.matrix(~ item + rater, data = mdf)   
mm_fe    <- mm_fe[, -1, drop = FALSE]                

# Align coefficients — mod_mfrm$beta holds item + rater coefficients
fe_coefs <- mod_mfrm$beta                             

if (ncol(mm_fe) != length(fe_coefs)) {
  cat(sprintf("  WARNING: mm columns (%d) != fe_coefs length (%d)\n",
              ncol(mm_fe), length(fe_coefs)))
  cat("  R2 statistics skipped.\n")
} else {
  fe_pred      <- as.vector(mm_fe %*% fe_coefs)
  fe_var       <- var(fe_pred)
  r2_marginal  <- fe_var / (fe_var + sigma2 + pi^2 / 3)
  r2_condition <- (fe_var + sigma2) / (fe_var + sigma2 + pi^2 / 3)
  cat(sprintf("  R2 marginal    = %.3f  (variance explained by fixed effects)\n",
              r2_marginal))
  cat(sprintf("  R2 conditional = %.3f  (variance explained by full model)\n",
              r2_condition))
}


# 8.  SAVE SUMMARY TABLES

## Item difficulty table
item_summary <- data.frame(
  item    = item_labels[seq_along(beta_est)],
  beta    = beta_est,
  beta_se = beta_se,
  beta_lo = beta_est - 1.96 * beta_se,
  beta_hi = beta_est + 1.96 * beta_se
)
write.csv(item_summary, "MFRM_item_difficulty.csv", row.names = FALSE)

## Rater severity table
rater_summary <- data.frame(
  rater     = seq_along(phi_est),
  phi_est   = phi_est,
  phi_se    = phi_se,
  phi_lower = phi_est - 1.96 * phi_se,
  phi_upper = phi_est + 1.96 * phi_se,
  severity  = ifelse(phi_est >  0.3, "Severe",
               ifelse(phi_est < -0.3, "Lenient", "Near-neutral"))
)
write.csv(rater_summary, "MFRM_rater_severity.csv", row.names = FALSE)

## Threshold table
threshold_summary <- data.frame(
  threshold = paste0("tau_", seq_along(tau_est)),
  tau_est   = tau_est,
  tau_se    = tau_se,
  tau_lo    = tau_est - 1.96 * tau_se,
  tau_hi    = tau_est + 1.96 * tau_se
)
write.csv(threshold_summary, "MFRM_thresholds.csv", row.names = FALSE)

cat("  Saved: MFRM_item_difficulty.csv\n")
cat("  Saved: MFRM_rater_severity.csv\n")
cat("  Saved: MFRM_thresholds.csv\n")


# 9.  PLOTS

# Plot 1: Student ability distribution
p1 <- ggplot(theta_mfrm, aes(x = theta_mean)) +
  geom_histogram(bins = 25, fill = "#8B2FC9", color = "white",
                 linewidth = 0.3) +
  geom_vline(xintercept = mean(theta_mfrm$theta_mean),
             color = "#E8A838", linewidth = 1, linetype = "dashed") +
  labs(title    = "MFRM: Distribution of Student Ability (theta)",
       subtitle = sprintf("N = %d   Mean = %.3f   SD = %.3f",
                          N, mean(theta_mfrm$theta_mean),
                          sd(theta_mfrm$theta_mean)),
       x = "Estimated theta (BLUP)", y = "Count") +
  theme_bw(base_size = 12)
ggsave("MFRM_plot_01_ability_distribution.png", p1,
       width = 6, height = 4, dpi = 150)

# Plot 2: Rater severity with 95% CI
p2 <- ggplot(rater_summary,
             aes(x = factor(rater), y = phi_est,
                 color = severity, fill = severity)) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "grey50") +
  geom_errorbar(aes(ymin = phi_lower, ymax = phi_upper),
                width = 0.15, linewidth = 0.8) +
  geom_point(size = 4) +
  scale_color_manual(values = c(Severe         = "#C0392B",
                                Lenient        = "#2C3E6B",
                                "Near-neutral" = "#5BA89E")) +
  scale_fill_manual(values  = c(Severe         = "#C0392B",
                                Lenient        = "#2C3E6B",
                                "Near-neutral" = "#5BA89E")) +
  labs(title    = "MFRM: Rater Severity Estimates (phi)",
       subtitle = "Points = MLE; bars = 95% CI\nPositive = more severe; Negative = more lenient",
       x = "Rater", y = "Severity (logit)",
       color = NULL, fill = NULL) +
  theme_bw(base_size = 12) +
  theme(legend.position = "bottom")
ggsave("MFRM_plot_02_rater_severity.png", p2,
       width = 6, height = 5, dpi = 150)

# Plot 3: Item difficulty
p3 <- ggplot(item_summary,
             aes(x = reorder(item, beta), y = beta)) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "grey50") +
  geom_errorbar(aes(ymin = beta_lo, ymax = beta_hi),
                width = 0.15, color = "#2C3E6B", linewidth = 0.8) +
  geom_point(color = "#2C3E6B", size = 4) +
  coord_flip() +
  labs(title    = "MFRM: Item Difficulty Estimates (beta)",
       subtitle = "Points = MLE; bars = 95% CI\nHigher = harder rubric criterion",
       x = "Rubric Criterion", y = "Difficulty (logit)") +
  theme_bw(base_size = 12)
ggsave("MFRM_plot_03_item_difficulty.png", p3,
       width = 6, height = 4, dpi = 150)

# Plot 4: Score threshold profile
p4 <- ggplot(threshold_summary,
             aes(x = threshold, y = tau_est)) +
  geom_errorbar(aes(ymin = tau_lo, ymax = tau_hi),
                width = 0.15, color = "#5BA89E", linewidth = 0.8) +
  geom_point(color = "#5BA89E", size = 4) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "grey50") +
  labs(title    = "MFRM: Score Threshold Estimates (tau)",
       subtitle = "Points = MLE; bars = 95% CI",
       x = "Score Threshold", y = "Threshold value (logit)") +
  theme_bw(base_size = 12)
ggsave("MFRM_plot_04_thresholds.png", p4,
       width = 6, height = 4, dpi = 150)

# Plot 5: Ability caterpillar (bottom and top 30 students)
theta_sorted <- theta_mfrm %>% arrange(theta_mean)
n_show       <- min(30, N)
theta_show   <- bind_rows(
  head(theta_sorted, n_show %/% 2),
  tail(theta_sorted, n_show %/% 2)
)

p5 <- ggplot(theta_show,
             aes(x = reorder(factor(student_id), theta_mean),
                 y = theta_mean)) +
  geom_point(color = "#8B2FC9", size = 2) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "grey50") +
  coord_flip() +
  labs(title    = "MFRM: Ability Estimates — Bottom & Top Students",
       subtitle = "Points = BLUP (conditional mode of random effect)",
       x = "Student ID", y = "Estimated theta") +
  theme_bw(base_size = 11)
ggsave("MFRM_plot_05_ability_caterpillar.png", p5,
       width = 6, height = 6, dpi = 150)

cat("Plots saved.\n")

######