%% Kalman filtering under model mismatch: CRB and MCRB
% Car tracking example. No additional MATLAB toolboxes are required.
% State x=[position; velocity]. Acceleration is independently redrawn
% once per sampling interval. GPS measures position only.
%
% CRB/MCRB in this script concern estimation of GPS variance R.
% They are NOT bounds on position/velocity. State estimation is assessed
% separately using RMSE and the true-model posterior covariance (PCRB).

clear; clc; close all;
% rng('shuffle');  % Uncomment if you want to explicitly reseed each run.

%% 1. True system and assumed filter
dt=1; F=[1 dt;0 1]; G=[0.5*dt^2;dt]; H=[1 0];
x0=[0;20]; P0=zeros(2);
sigmaA_true=2; sigmaGPS_true=5;
Qtrue=sigmaA_true^2*(G*G'); Rtrue=sigmaGPS_true^2;

% Deliberate model mismatch: filter underestimates acceleration variability.
sigmaA_assumed=0.5;
Qwrong=sigmaA_assumed^2*(G*G');

N=80;                         % observations in each record
M=150;                        % independent Monte-Carlo records
[Z,X]=generateRecords(M,N,F,G,H,x0,sigmaA_true,sigmaGPS_true);

fprintf('True acceleration SD: %.2f m/s^2; assumed: %.2f m/s^2\n', ...
    sigmaA_true,sigmaA_assumed);
fprintf('True GPS variance R: %.2f m^2\n\n',Rtrue);

%% 2. Filter every record using true and mismatched models
XhatTrue=zeros(2,N,M); XhatWrong=zeros(2,N,M);
Ptrue=zeros(2,2,N); Pwrong=zeros(2,2,N);
for r=1:M
    [xh1,pc1]=kf(Z(r,:),F,H,Qtrue,Rtrue,x0,P0);
    [xh2,pc2]=kf(Z(r,:),F,H,Qwrong,Rtrue,x0,P0);
    XhatTrue(:,:,r)=xh1; XhatWrong(:,:,r)=xh2;
    if r==1, Ptrue=pc1; Pwrong=pc2; end
end

%% 3. State RMSE and true-model PCRB
rmseTrue=zeros(2,N); rmseWrong=zeros(2,N);
for k=1:N
    for q=1:2
        e1=squeeze(X(q,k+1,:)-XhatTrue(q,k,:));
        e2=squeeze(X(q,k+1,:)-XhatWrong(q,k,:));
        rmseTrue(q,k)=sqrt(mean(e1.^2));
        rmseWrong(q,k)=sqrt(mean(e2.^2));
    end
end
pcrbStd=zeros(2,N); reportedWrongStd=zeros(2,N);
for k=1:N
    pcrbStd(:,k)=sqrt(max(diag(Ptrue(:,:,k)),0));
    reportedWrongStd(:,k)=sqrt(max(diag(Pwrong(:,:,k)),0));
end
t=(1:N)*dt;

%% 4. Find pseudo-true R and calculate CRB/MCRB
% Estimate eta=log(R), so R=exp(eta)>0.
% Rstar maximizes expected assumed log-likelihood under TRUE data.
etaLo=log(0.5); etaHi=log(150);
fCorrect=@(eta)-meanLL(Z,F,H,Qtrue,exp(eta),x0,P0);
fWrong=@(eta)-meanLL(Z,F,H,Qwrong,exp(eta),x0,P0);
etaCorrect=fminbnd(fCorrect,etaLo,etaHi);
etaStar=fminbnd(fWrong,etaLo,etaHi);
Rstar=exp(etaStar);

% A=-E_true[d2 log f/deta2], B=E_true[(d log f/deta)^2].
% Correct specification: B=A, hence CRB_eta=1/A.
% Misspecification: generally B~=A, hence sandwich MCRB_eta=B/A^2.
h=2e-3;
[Acorrect,Bcorrect]=calcAB(Z,F,H,Qtrue,etaCorrect,h,x0,P0);
[Awrong,Bwrong]=calcAB(Z,F,H,Qwrong,etaStar,h,x0,P0);
CRBeta=1/Acorrect;
MCRBeta=Bwrong/(Awrong^2);

% Delta method converts variance for eta=log(R) to variance for R.
CRBR=Rtrue^2*CRBeta;
MCRBR=Rstar^2*MCRBeta;
naiveWrongR=Rstar^2/Awrong; % inverse-Hessian only; not valid sandwich MCRB

%% 5. Empirical parameter-estimator variance over independent records
RfitTrue=zeros(M,1); RfitWrong=zeros(M,1);
fprintf('Fitting R separately to %d records...\n',M);
for r=1:M
    z=Z(r,:);
    RfitTrue(r)=exp(fminbnd(@(e)-oneLL(z,F,H,Qtrue,exp(e),x0,P0),etaLo,etaHi));
    RfitWrong(r)=exp(fminbnd(@(e)-oneLL(z,F,H,Qwrong,exp(e),x0,P0),etaLo,etaHi));
end
empVarTrue=var(RfitTrue,0); empVarWrong=var(RfitWrong,0);

fprintf('\nCorrect-model fitted R: %.3f m^2\n',exp(etaCorrect));
fprintf('Mismatched-model pseudo-true R*: %.3f m^2\n',Rstar);
fprintf('Pseudo-true shift R* - Rtrue: %.3f m^2\n',Rstar-Rtrue);
fprintf('\nCorrect model: A=%.5g, B=%.5g, B/A=%.4f\n', ...
    Acorrect,Bcorrect,Bcorrect/Acorrect);
fprintf('Wrong-Q model: A=%.5g, B=%.5g, B/A=%.4f\n', ...
    Awrong,Bwrong,Bwrong/Awrong);
fprintf('\nCRB for R (correct model): %.6g (m^2)^2\n',CRBR);
fprintf('MCRB for R (wrong-Q model): %.6g (m^2)^2\n',MCRBR);
fprintf('Empirical variance, correct fit: %.6g\n',empVarTrue);
fprintf('Empirical variance, wrong-Q fit: %.6g\n',empVarWrong);

%% FIGURE 1. Position: one trajectory
r=1;
figure('Color','w','Name','Position tracking');
plot(t,squeeze(X(1,2:N+1,r)),'k-','LineWidth',1.7); hold on;
plot(t,Z(r,:),'.','Color',[0.65 0.65 0.65],'MarkerSize',9);
plot(t,XhatTrue(1,:,r),'b-','LineWidth',1.4);
plot(t,XhatWrong(1,:,r),'r--','LineWidth',1.4);
grid on; box on; xlabel('Time (s)'); ylabel('Position (m)');
title('Position tracking: true state and Kalman estimates');
legend('True position','GPS measurements','True-model KF', ...
    'Mismatched-Q KF','Location','best');

%% FIGURE 2. Velocity: one trajectory
figure('Color','w','Name','Velocity tracking');
plot(t,squeeze(X(2,2:N+1,r)),'k-','LineWidth',1.7); hold on;
plot(t,XhatTrue(2,:,r),'b-','LineWidth',1.4);
plot(t,XhatWrong(2,:,r),'r--','LineWidth',1.4);
grid on; box on; xlabel('Time (s)'); ylabel('Velocity (m/s)');
title('Velocity tracking');
legend('True velocity','True-model KF','Mismatched-Q KF','Location','best');

%% FIGURE 3. RMSE versus true-model PCRB standard deviation
figure('Color','w','Name','RMSE and PCRB');
subplot(2,1,1);
plot(t,rmseTrue(1,:),'b-','LineWidth',1.5); hold on;
plot(t,rmseWrong(1,:),'r--','LineWidth',1.5);
plot(t,pcrbStd(1,:),'k:','LineWidth',1.8);
grid on; box on; ylabel('Position error (m)');
title('Position RMSE and true-model PCRB');
legend('True-model KF RMSE','Mismatched KF RMSE','PCRB std. dev.','Location','best');
subplot(2,1,2);
plot(t,rmseTrue(2,:),'b-','LineWidth',1.5); hold on;
plot(t,rmseWrong(2,:),'r--','LineWidth',1.5);
plot(t,pcrbStd(2,:),'k:','LineWidth',1.8);
grid on; box on; xlabel('Time (s)'); ylabel('Velocity error (m/s)');
title('Velocity RMSE and true-model PCRB');
legend('True-model KF RMSE','Mismatched KF RMSE','PCRB std. dev.','Location','best');

%% FIGURE 4. Is the mismatched filter's reported uncertainty trustworthy?
figure('Color','w','Name','Uncertainty calibration');
subplot(2,1,1);
plot(t,rmseWrong(1,:),'r-','LineWidth',1.5); hold on;
plot(t,reportedWrongStd(1,:),'Color',[0.1 0.5 0.2], ...
    'LineStyle','--','LineWidth',1.5);
plot(t,pcrbStd(1,:),'k:','LineWidth',1.8);
grid on; box on; ylabel('Metres');
title('Position: actual RMSE versus reported standard deviation');
legend('Mismatched-filter RMSE','Its reported std. dev.','True-model PCRB std. dev.','Location','best');
subplot(2,1,2);
plot(t,rmseWrong(2,:),'r-','LineWidth',1.5); hold on;
plot(t,reportedWrongStd(2,:),'Color',[0.1 0.5 0.2], ...
    'LineStyle','--','LineWidth',1.5);
plot(t,pcrbStd(2,:),'k:','LineWidth',1.8);
grid on; box on; xlabel('Time (s)'); ylabel('m/s');
title('Velocity: actual RMSE versus reported standard deviation');
legend('Mismatched-filter RMSE','Its reported std. dev.','True-model PCRB std. dev.','Location','best');

%% FIGURE 5. CRB, MCRB and empirical parameter variance
figure('Color','w','Name','CRB and MCRB');
vals=[empVarTrue CRBR empVarWrong MCRBR naiveWrongR];
bar(vals,0.65); grid on; box on;
set(gca,'XTickLabel',{'Empirical correct','CRB correct', ...
    'Empirical mismatch','MCRB mismatch','Naive 1/A mismatch'});
xtickangle(18);
ylabel('Variance of R estimate ((m^2)^2)');
title('Parameter-estimation variance: classical CRB and sandwich MCRB');

%% FIGURE 6. Likelihood curves reveal the pseudo-true parameter
Rgrid=linspace(2,80,100); ll1=zeros(size(Rgrid)); ll2=ll1;
for j=1:numel(Rgrid)
    ll1(j)=meanLL(Z,F,H,Qtrue,Rgrid(j),x0,P0);
    ll2(j)=meanLL(Z,F,H,Qwrong,Rgrid(j),x0,P0);
end
ll1=ll1-max(ll1); ll2=ll2-max(ll2);
figure('Color','w','Name','Pseudo-true parameter');
plot(Rgrid,ll1,'b-','LineWidth',1.6); hold on;
plot(Rgrid,ll2,'r--','LineWidth',1.6);
yl=ylim;
plot([Rtrue Rtrue],yl,'k:','LineWidth',1.5);
plot([Rstar Rstar],yl,'r:','LineWidth',1.5);
grid on; box on;
xlabel('Assumed GPS variance R (m^2)');
ylabel('Average log-likelihood relative to its maximum');
title('Correct and mismatched likelihoods');
legend('Correct Q','Wrong Q','Physical R','Pseudo-true R^*','Location','best');

%% Command-window summary
fprintf('\nKEY INTERPRETATION\n');
fprintf('1. The wrong-Q filter assumes smoother motion than the car really has.\n');
fprintf('2. Its reported covariance is a model-based claim, not guaranteed truth.\n');
fprintf('3. RMSE measures actual state-estimation performance over simulations.\n');
fprintf('4. True-model posterior covariance is the PCRB here; the true KF attains it.\n');
fprintf('5. Correct model: B approximately equals A, so CRB_eta=1/A.\n');
fprintf('6. Wrong model: use sandwich MCRB_eta=B/A^2, not just 1/A.\n');
fprintf('7. Rstar-Rtrue is pseudo-true bias; MCRB describes variance around Rstar.\n');

%% ------------------------- LOCAL FUNCTIONS -----------------------------

function [Z,X]=generateRecords(M,N,F,G,H,x0,sigmaA,sigmaGPS)
Z=zeros(M,N); X=zeros(2,N+1,M);
for r=1:M
    x=x0; X(:,1,r)=x;
    for k=1:N
        a=sigmaA*randn;
        x=F*x+G*a;
        Z(r,k)=H*x+sigmaGPS*randn;
        X(:,k+1,r)=x;
    end
end
end

function [xhHist,Phist,ll]=kf(z,F,H,Q,R,x0,P0)
N=numel(z); xh=x0; P=P0; I=eye(2);
xhHist=zeros(2,N); Phist=zeros(2,2,N); ll=0;
for k=1:N
    % Prediction
    xp=F*xh; Pp=F*P*F'+Q;
    % Innovation and its variance
    nu=z(k)-H*xp; S=H*Pp*H'+R;
    ll=ll-0.5*(log(2*pi)+log(S)+nu^2/S);
    % Update
    K=(Pp*H')/S; xh=xp+K*nu;
    C=I-K*H;
    P=C*Pp*C'+K*R*K';       % Joseph covariance update
    P=0.5*(P+P');
    xhHist(:,k)=xh; Phist(:,:,k)=P;
end
end

function ll=oneLL(z,F,H,Q,R,x0,P0)
[~,~,ll]=kf(z,F,H,Q,R,x0,P0);
end

function value=meanLL(Z,F,H,Q,R,x0,P0)
M=size(Z,1); total=0;
for r=1:M
    total=total+oneLL(Z(r,:),F,H,Q,R,x0,P0);
end
value=total/M;
end

function [A,B]=calcAB(Z,F,H,Q,eta,h,x0,P0)
M=size(Z,1); score=zeros(M,1); second=zeros(M,1);
for r=1:M
    z=Z(r,:);
    L0=oneLL(z,F,H,Q,exp(eta),x0,P0);
    Lp=oneLL(z,F,H,Q,exp(eta+h),x0,P0);
    Lm=oneLL(z,F,H,Q,exp(eta-h),x0,P0);
    score(r)=(Lp-Lm)/(2*h);
    second(r)=(Lp-2*L0+Lm)/(h^2);
end
A=-mean(second); B=mean(score.^2);
if A<=0
    warning('A is non-positive. Increase M or check numerical derivatives.');
end
end