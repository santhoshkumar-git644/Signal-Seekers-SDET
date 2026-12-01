
M = 10;                     
sigma2_true = 4;            
mu_vec = -10:1:10;          
N_mc = 100000;              

num_mu = length(mu_vec);

MML_cov_emp   = zeros(1, num_mu);   
MCRB_theory   = zeros(1, num_mu);   
MCRB_sample   = zeros(1, num_mu);   
MML_mse_emp   = zeros(1, num_mu);   
LB_theory     = zeros(1, num_mu);  
CRB_matched   = zeros(1, num_mu);  

fprintf('Running Monte Carlo simulations for Example 1 (Variance Estimation)...\n');

for i = 1:num_mu
    mu_bar = mu_vec(i);
    theta_0 = sigma2_true + mu_bar^2;
    X = mu_bar + sqrt(sigma2_true) * randn(M, N_mc);
    theta_hat_mml = mean(X.^2, 1); 
    MML_cov_emp(i) = mean((theta_hat_mml - theta_0).^2);
    
    MCRB_theory(i) = (2 * sigma2_true^2 + 4 * sigma2_true * mu_bar^2) / M;

    sample_mcrb_per_trial = mean((X.^2 - theta_hat_mml).^2, 1) / M;
    MCRB_sample(i) = mean(sample_mcrb_per_trial);
    
    MML_mse_emp(i) = mean((theta_hat_mml - sigma2_true).^2);
    r_bias = -mu_bar^2;
    LB_theory(i) = MCRB_theory(i) + r_bias^2;
    CRB_matched(i) = (2 * sigma2_true^2) / M;
end

fprintf('Simulation finished.\n');


figure('Name', 'Fig 1: Error Covariance w.r.t Pseudo-True Parameter');
semilogy(mu_vec, MML_cov_emp, 'ro-', 'LineWidth', 1.5, 'MarkerSize', 6, 'MarkerFaceColor', 'r'); hold on;
semilogy(mu_vec, MCRB_theory, 'gd--', 'LineWidth', 1.5, 'MarkerSize', 6, 'MarkerFaceColor', 'g');
semilogy(mu_vec, MCRB_sample, 'ms:', 'LineWidth', 1.5, 'MarkerSize', 6);
grid on;
xlabel('True mean value $\bar{\mu}$', 'Interpreter', 'latex', 'FontSize', 12);
ylabel('Error covariance \& Bounds', 'Interpreter', 'latex', 'FontSize', 12);
title('Fig. 1 -- Error covariance of MML estimator and MCRB($\theta_0$) vs $\bar{\mu}$', 'Interpreter', 'latex', 'FontSize', 12);
legend('MML (Empirical Covariance)', 'MCRB($\theta_0$) (Theoretical)', 'MCRB\_est (Sample Estimate)', ...
       'Interpreter', 'latex', 'Location', 'North');
ylim([1, 200]);
xlim([-10, 10]);

figure('Name', 'Fig 2: MSE & Bounds w.r.t True Variance');
semilogy(mu_vec, MML_mse_emp, 'ro-', 'LineWidth', 1.5, 'MarkerSize', 6, 'MarkerFaceColor', 'r'); hold on;
semilogy(mu_vec, LB_theory, 'gd--', 'LineWidth', 1.5, 'MarkerSize', 6, 'MarkerFaceColor', 'g');
semilogy(mu_vec, CRB_matched, 'bs-', 'LineWidth', 1.5, 'MarkerSize', 6, 'MarkerFaceColor', 'b');
grid on;
xlabel('True mean value $\bar{\mu}$', 'Interpreter', 'latex', 'FontSize', 12);
ylabel('MSE \& Bounds', 'Interpreter', 'latex', 'FontSize', 12);
title('Fig. 2 -- MSE of MML estimator, LB($\bar{\sigma}^2$), and Matched CRB($\bar{\sigma}^2$) vs $\bar{\mu}$', 'Interpreter', 'latex', 'FontSize', 12);
legend('MML (Empirical MSE)', 'LB($\bar{\sigma}^2$) (MCRB + Bias$^2$)', 'CRB($\bar{\sigma}^2$) (Matched)', ...
       'Interpreter', 'latex', 'Location', 'North');
ylim([1, 2000]);
xlim([-10, 10]);
