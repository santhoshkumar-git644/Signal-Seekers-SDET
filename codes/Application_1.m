
N = 8;                    
M = 3 * N;                 
sigma2_true = 4;            
rho_vec = 0:0.1:0.99;       
N_mc = 50000;               

num_rho = length(rho_vec);

MML_mse_emp   = zeros(1, num_rho);  
MCRB_theory   = zeros(1, num_rho);  
MCRB_sample   = zeros(1, num_rho);   
CRB_matched   = zeros(1, num_rho);   

fprintf('Running Monte Carlo simulations for Example 2 (Power Estimation)...\n');

for i = 1:num_rho
    rho = rho_vec(i);
    
    [I_idx, J_idx] = meshgrid(1:N, 1:N);
    Sigma = rho.^abs(I_idx - J_idx);
    
    M_cov = sigma2_true * Sigma;
    L = chol(M_cov, 'lower');
    
    power_m = zeros(M, N_mc);   
    
    for mc = 1:N_mc
        Z = randn(N, M);
        X = L * Z;              
        
        power_m(:, mc) = sum(X.^2, 1)';
    end
    
    theta_hat_mml = mean(power_m, 1) / N;  
    
    MML_mse_emp(i) = mean((theta_hat_mml - sigma2_true).^2);
    
    tr_Sigma2 = trace(Sigma * Sigma);
    MCRB_theory(i) = (2 * sigma2_true^2 / (M * N^2)) * tr_Sigma2;
    
    sample_mcrb_per_trial = mean((power_m - N * theta_hat_mml).^2, 1) / (N^2 * M);
    MCRB_sample(i) = mean(sample_mcrb_per_trial);
    
    CRB_matched(i) = (2 * sigma2_true^2) / (M * N);
end

fprintf('Simulation finished.\n');

figure('Name', 'Fig 3: MSE & Bounds vs Correlation Coefficient');
plot(rho_vec, MML_mse_emp, 'ro-', 'LineWidth', 1.5, 'MarkerSize', 6, 'MarkerFaceColor', 'r'); hold on;
plot(rho_vec, MCRB_theory, 'gd--', 'LineWidth', 1.5, 'MarkerSize', 6, 'MarkerFaceColor', 'g');
plot(rho_vec, MCRB_sample, 'ms:', 'LineWidth', 1.5, 'MarkerSize', 6);
plot(rho_vec, CRB_matched, 'bs-', 'LineWidth', 1.5, 'MarkerSize', 6, 'MarkerFaceColor', 'b');
grid on;
xlabel('One-lag coefficient: \rho', 'FontSize', 12);
ylabel('MSE & Bounds', 'FontSize', 12);
title('Fig. 3 – MSE of MML estimator, MCRB, sample estimated MCRB, and Matched CRB vs \rho', 'FontSize', 12);
legend('MML (Empirical MSE)', 'MCRB (Theoretical)', 'MCRB\_est (Sample Estimate)', 'CRB (Matched)', ...
       'Location', 'NorthWest');
ylim([0.1, 1.2]);
xlim([0, 1]);
