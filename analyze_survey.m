function analyze_survey(csvFile)

%% load data
T = readtable(csvFile);

%% Clean data
T(:,[1:4 6:17]) = [];
T(T.Progress<10,:) = [];

%% Report demographics
clc;
fprintf('%2.0f%% medical, %2.0f%% Danforth, %2.0f%% other\n',...
  100*mean(string(T.Q1_Affiliationcampus)=="Medical"),...
  100*mean(string(T.Q1_Affiliationcampus)=="Danforth"),...
  100*mean(string(T.Q1_Affiliationcampus)=="Other"));

[uniDept,~,iC] = unique(T.Q2_DeptName);
counts = histc(iC,1:max(iC));
[~,srti] = sort(counts,'desc');
disp([uniDept(srti(1:10)) num2cell(counts(srti(1:10)))]);

fprintf('%2.0f%% Associate, %2.0f%% Scholar, %2.0f%% Other\n',...
  100*mean(string(T.Q3_Title)=="Postdoctoral Associate"),...
  100*mean(string(T.Q3_Title)=="Postdoctoral Research Scholar"),...
  100*mean(string(T.Q3_Title)=="Other"));

fprintf('%2.1f +/- %2.1f years as post-doc\n',nanmean(T.Q4_FullYrsasPostdoc),nanstd(T.Q4_FullYrsasPostdoc));

fprintf('%2.0f%% Domestic, %2.0f%% International\n',...
  100*mean(string(T.Q5_IntlorDomestic)=="Domestic"),...
  100*mean(string(T.Q5_IntlorDomestic)=="International"));

%% Staff or Trainee, Faculty?
fprintf('%2.0f%% Staff, %2.0f%% Trainee, %2.0f%% Both %2.0f%% Neither\n',...
  100*mean(string(T.Q6a_StaffTraineeBoth)=="Staff"),...
  100*mean(string(T.Q6a_StaffTraineeBoth)=="Trainee"),...
  100*mean(string(T.Q6a_StaffTraineeBoth)=="Both"),...
  100*mean(string(T.Q6a_StaffTraineeBoth)=="Neither"));

fprintf('Faculty?: %2.0f%% No, %2.0f%% Yes\n',...
  100*mean(string(T.Q8_Faculty_)=="No"),...
  100*mean(string(T.Q8_Faculty_)=="Yes"));

%% Salutations
fprintf('%2.0f%% Yes, %2.0f%% Indifferent, %2.0f%% No %2.0f%% Declined to state\n',...
  100*mean(string(T.Q7_SalutationDiff_)=="Yes"),...
  100*mean(string(T.Q7_SalutationDiff_)=="Indifferent"),...
  100*mean(string(T.Q7_SalutationDiff_)=="No"),...
  100*mean(cellfun(@isempty,T.Q7_SalutationDiff_)));

%% cross-tab analysis
msk = ...
      ismember(T.Q5_IntlorDomestic,{'International','Domestic'}) & ...
      ismember(T.Q1_Affiliationcampus,{'Danforth','Medical'}) & ...
      ismember(T.Q3_Title,{'Postdoctoral Associate','Postdoctoral Research Scholar'}) & ...
      ismember(T.Q6a_StaffTraineeBoth,{'Staff','Trainee'});

y = categorical(strcmp(T.Q6a_StaffTraineeBoth(msk),'Trainee'));

X = array2table(categorical(...
                [strcmp(T.Q5_IntlorDomestic(msk),'Domestic') ...
                 strcmp(T.Q1_Affiliationcampus(msk),'Medical') ...
                 strcmp(T.Q3_Title(msk),'Postdoctoral Research Scholar') ]));
X.y = y;
X.Properties.VariableNames = {'Immigration status','Campus affiliation','Employee status','Identity Label'};

opt = statset('fitglm');
opt.MaxIter = 1000;
rng(10)
G0 = fitglm(X,'interactions','distribution','binomial','Link','logit','ResponseVar','Identity Label','Intercept',true,'DispersionFlag',true,'Options',opt);

fprintf('%2.1f%% Trainee bias for Medical, %2.1f%% Staff bias for Danforth',...
  mean(double(y(X.("Campus affiliation")=='true'))-1)*100,(1-mean(double(y(X.("Campus affiliation")=='false'))-1))*100)


rng(0)
cv = cvpartition(numel(y), 'KFold',5);
accuracy = zeros(1, cv.NumTestSets);
logLikelihood = zeros(1, cv.NumTestSets);
G = cell(cv.NumTestSets,1);
for iFold = 1:cv.NumTestSets
    trainIdx = cv.training(iFold);
    testIdx = cv.test(iFold);
    %G{iFold} = fitglm(X(trainIdx,[1,2,end]),'interactions','distribution','binomial','Link','logit','ResponseVar','Identity Label','Intercept',true,'DispersionFlag',true,'Options',opt);
    G{iFold} = fitglm(X(trainIdx,:),'interactions','distribution','binomial','Link','logit','ResponseVar','Identity Label','Intercept',true,'DispersionFlag',true,'Options',opt);
    yHat = predict(G{iFold}, X(testIdx,1:end-1))>=0.5;
    accuracy(iFold) = sum(yHat == (y(testIdx)=='true')) / numel(testIdx);
    logLikelihood(iFold) = sum(log(G{iFold}.predict(X(testIdx,1:end-1))));
end
[~,maxi] = max(accuracy);
clc
disp(G{maxi})



















