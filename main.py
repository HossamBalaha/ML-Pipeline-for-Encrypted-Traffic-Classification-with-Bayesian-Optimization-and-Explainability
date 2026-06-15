# Import the os module for operating system dependent functionality.
import os

# Import the numpy module for numerical operations.
import numpy as np

# Import the pandas module for data manipulation and analysis.
import pandas as pd

# Import the pyplot module from matplotlib for plotting.
import matplotlib.pyplot as plt

# Import the OptunaTuningClassification class from the HMB.MachineLearningHelper module.
from HMB.MachineLearningHelper import OptunaTuningClassification

# Import the OptunaTuningClassificationTesting class from the HMB.MachineLearningHelper module.
from HMB.MachineLearningHelper import OptunaTuningClassificationTesting

# Import the OptunaTuningClassificationTrials class from the HMB.MachineLearningHelper module.
from HMB.MachineLearningHelper import OptunaTuningClassificationTrials

# Import the OptunaTuningClassificationTrialsStatistics class from the HMB.MachineLearningHelper module.
from HMB.MachineLearningHelper import OptunaTuningClassificationTrialsStatistics

# Import the SHAPExplainer class from the HMB.ExplainabilityHelper module.
from HMB.ExplainabilityHelper import SHAPExplainer

# Check if the script is being run as the main program.
if (__name__ == "__main__"):
  # Set the current phase of execution to TRAINING.
  currentPhase = "TRAINING"

  # Set the DPI for saved figures to 300 for high quality.
  dpi = 300

  # Set the number of top experiments to consider for testing and trial runs.
  numOfTopExperiments = 5

  # Define the restricted metrics for statistical analysis.
  restrictedMetricsForStatistics = [
    "Precision",
    "Recall",
    "F1",
    "Accuracy",
    "Specificity",
    "BAC",
  ]

  # Define the target column name in the CSV files.
  targetColumn = "label"

  # Define the mapping of system names to more descriptive names using CamelCase keys.
  mapping = {
    "MultiTotalDSCleaned": "MultiTotalDS",
  }

  # Define the base directory containing the CSV files.
  baseDir = r"/path/to/the/directory/with/csv/files"

  # List all CSV files in the base directory that do not contain All_Systems.
  csvFiles = [
    el for el in os.listdir(baseDir)
    if (el.endswith(".csv") and "All_Systems" not in el)
  ]

  # Sort the list of CSV files alphabetically.
  csvFiles = sorted(csvFiles)

  # Print the list of CSV files to be processed.
  print("CSV Files:", csvFiles)

  # Check if the current phase is TRAINING or ALL.
  if (currentPhase in ["TRAINING", "ALL"]):
    # Print a message indicating the start of the training and tuning process.
    print("Starting the training and tuning process...")

    # Iterate over each CSV file in the list.
    for file in csvFiles:
      # Print the name of the file being processed.
      print(f"Processing file: {file}")

      # Extract the base name of the file without the extension.
      baseName = os.path.splitext(file)[0]

      # Initialize the OptunaTuningClassification tuner.
      tuner = OptunaTuningClassification(
        baseDir=baseDir,
        scalers=["Standard", "MinMax", "MaxAbs", "Robust", "L1", "L2", "Normalizer", "QT", None],
        models=["RF", "LR", "XGB", "SGD", "SVC", "KNN", "AB", "LGBM"],
        fsTechs=["PCA", "RF", "LDA", "RFE", "Chi2", "ANOVA", "MI", None],
        fsRatios=[10, 20, 25, 30, 40, 50, 60, 70, 75, 80, 90, 100],
        dataBalanceTechniques=[None],
        outliersTechniques=[
          "IQR", "ZScore", "IForest", "LOF", "EllipticEnvelope",
          "OCSVM", "DBSCAN", "Mahalanobis", None
        ],
        datasetFilename=file,
        storageFolderPath=os.path.join(baseDir, f"OptunaResults{baseName}"),
        testFilename=None,
        testRatio=0.2,
        contamination=0.05,
        numTrials=250,
        prefix="Optuna",
        samplerTech="TPE",
        targetColumn=targetColumn,
        dropFirstColumn=True,
        dropNAColumns=True,
        encodeCategorical=True,
        saveFigures=True,
        eps=1e-8,
        loadStudy=False,
        verbose=True,
      )

      # Execute the tuning process.
      tuner.Tune()

      # Print the best parameters found by the tuner.
      print(tuner.GetBestParams())

      # Print the best value found by the tuner.
      print(tuner.GetBestValue())

  # Check if the current phase is TESTING or ALL.
  if (currentPhase in ["TESTING", "ALL"]):
    # Print a message indicating the start of the testing and evaluation process.
    print(
      "Starting the testing and evaluation process using the best parameters "
      "obtained from a previous training run..."
    )

    # Iterate over each CSV file in the list.
    for file in csvFiles:
      # Print the name of the file being processed.
      print(f"Processing file: {file}")

      # Extract the base name of the file without the extension.
      baseName = os.path.splitext(file)[0]

      # Construct the full path to the dataset file.
      datasetFilePath = os.path.join(baseDir, file)

      # Construct the path to the experiment results folder.
      experimentPath = os.path.join(baseDir, f"OptunaResults{baseName}")

      # Construct the path to the testing results storage directory.
      storageDir = os.path.join(experimentPath, "TestingResults")

      # Create the storage directory if it does not exist.
      os.makedirs(storageDir, exist_ok=True)

      # Execute the testing process using the best parameters.
      OptunaTuningClassificationTesting(
        datasetFilePath=datasetFilePath,
        experimentPath=experimentPath,
        storageDir=storageDir,
        dpi=dpi,
        T=500,
        numberOfTopExperiments=numOfTopExperiments,
        plotCounterfactualOutcomes=False,
        sortByMetric="Weighted Average",
      )

  # Check if the current phase is TRIALS or ALL.
  if (currentPhase in ["TRIALS", "ALL"]):
    # Print a message indicating the start of the trial runs.
    print(
      "Starting the trial runs to evaluate the performance of the best parameters "
      "obtained from a previous training run across multiple trials..."
    )

    # Iterate over each CSV file in the list.
    for file in csvFiles:
      # Print the name of the file being processed.
      print(f"Processing file: {file}")

      # Extract the base name of the file without the extension.
      baseName = os.path.splitext(file)[0]

      # Construct the full path to the dataset file.
      datasetFilePath = os.path.join(baseDir, file)

      # Construct the path to the experiment results folder.
      experimentPath = os.path.join(baseDir, f"OptunaResults{baseName}")

      # Construct the path to the trial results storage directory.
      storageDir = os.path.join(experimentPath, "TrialResults")

      # Create the storage directory if it does not exist.
      os.makedirs(storageDir, exist_ok=True)

      # Execute the trial runs process.
      OptunaTuningClassificationTrials(
        datasetFilePath=datasetFilePath,
        experimentPath=experimentPath,
        storageDir=storageDir,
        noOfTrials=10,
        dpi=dpi,
        T=50,
        numberOfTopExperiments=numOfTopExperiments,
        sortByMetric="Weighted Average",
      )

  # Check if the current phase is STATISTICS or ALL.
  if (currentPhase in ["STATISTICS", "ALL"]):
    # Import the confusion_matrix function from sklearn.metrics.
    from sklearn.metrics import confusion_matrix

    # Import the ExtractDataFromSummaryFile function from HMB.StatisticalAnalysisHelper.
    from HMB.StatisticalAnalysisHelper import ExtractDataFromSummaryFile

    # Import the PlotMetrics function from HMB.StatisticalAnalysisHelper.
    from HMB.StatisticalAnalysisHelper import PlotMetrics

    # Import the StatisticalAnalysis function from HMB.StatisticalAnalysisHelper.
    from HMB.StatisticalAnalysisHelper import StatisticalAnalysis

    # Print a message indicating the start of the statistical analysis.
    print(
      "Starting the statistical analysis of the trial results obtained from multiple runs "
      "using the best parameters from a previous training run..."
    )

    # Initialize an empty dictionary to store the history of all files.
    allHistory = {}

    # Iterate over each CSV file in the list with its index.
    for i, file in enumerate(csvFiles):
      # Print the name of the file being processed.
      print(f"Processing file: {file}")

      # Extract the base name of the file without the extension.
      baseName = os.path.splitext(file)[0]

      # Construct the path to the experiment results folder.
      experimentPath = os.path.join(baseDir, f"OptunaResults{baseName}")

      # Construct the path to the trial results folder.
      trialResultsPath = os.path.join(experimentPath, "TrialResults")

      # Construct the path to the statistics storage folder.
      statisticsStoragePath = os.path.join(experimentPath, "Statistics")

      # Create the statistics storage directory if it does not exist.
      os.makedirs(statisticsStoragePath, exist_ok=True)

      # Execute the trials statistics process.
      fileHistory = OptunaTuningClassificationTrialsStatistics(
        trialResultsPath=trialResultsPath,
        statisticsStoragePath=statisticsStoragePath,
        dpi=dpi,
        plotMetricsIndividual=False,
        plotMetricsOverall=False,
        includeAverageInPlots=False,
      )

      # Get the first key from the file history dictionary.
      key = list(fileHistory.keys())[0]

      # Extract the metrics DataFrame from the file history.
      dfMetrics = fileHistory[key]["dfMetrics"]

      # Check if there are restricted metrics for statistics.
      if (restrictedMetricsForStatistics):
        # Filter the DataFrame to keep only the specified metrics.
        filteredMetrics = [
          metric
          for metric in dfMetrics.columns
          if (metric in restrictedMetricsForStatistics)
        ]

        # Store the filtered metrics in the all history dictionary.
        allHistory[mapping[baseName]] = dfMetrics[filteredMetrics]

        # Print a message indicating the applied metric restriction.
        print(
          f"\u2713 Applied metric restriction. Metrics included in the analysis "
          f"for {mapping[baseName]}: {filteredMetrics}"
        )

      # Print a message indicating the extracted trial history statistics.
      print(f"\u2713 Extracted trial history statistics for file: {file} and stored under key: {mapping[baseName]}")

      # Print the current keys in the all history dictionary.
      print(f"Current keys in allHistory: {list(allHistory.keys())}")

      # Print the current record keys for the current system.
      print(f"Current record keys for {mapping[baseName]}: {list(allHistory[mapping[baseName]].keys())}")

      # Print a sample of the metrics DataFrame for the current system.
      print(f"Sample of the metrics DataFrame for {mapping[baseName]}:")
      print(dfMetrics.head())

      # Clear all figures to free up memory after processing each file.
      plt.close("all")

    # Initialize an empty list for the systems row.
    systemsRow = []

    # Initialize an empty list for the metrics row.
    metricsRow = []

    # Initialize an empty list for the data rows.
    dataRows = []

    # Get the list of systems from the all history dictionary.
    systems = list(allHistory.keys())

    # Get the list of metrics names from the first system in the all history dictionary.
    metricsNames = allHistory[systems[0]].columns.tolist()

    # Print the list of systems.
    print("Systems:", systems)

    # Print the list of metrics names.
    print("Metrics Names:", metricsNames)

    # Iterate over each system in the systems list.
    for system in systems:
      # Check if the system is in the mapping dictionary.
      if (system in mapping):
        # Update the system name using the mapping dictionary.
        system = mapping[system]

      # Extend the systems row with the system name and empty strings.
      systemsRow.extend([system] + [""] * (len(metricsNames) - 1))

      # Extend the metrics row with the metrics names.
      metricsRow.extend(metricsNames)

    # Get the number of records from the first system in the all history dictionary.
    noOfRecords = len(allHistory[systems[0]])

    # Iterate over the range from 1 to the number of records.
    for i in range(1, noOfRecords):
      # Initialize an empty row list.
      row = []

      # Iterate over each system in the systems list.
      for system in systems:
        # Get the metrics DataFrame for the current system.
        dfMetrics = allHistory[system]

        # Extend the row with the values from the current row of the metrics DataFrame.
        row.extend(dfMetrics.iloc[i].tolist())

      # Append the row to the data rows list.
      dataRows.append(row)

    # Create the final DataFrame from the data rows and systems row.
    finalDf = pd.DataFrame(dataRows, columns=systemsRow)

    # Insert the metrics row as the first row in the DataFrame at index 0.
    finalDf.loc[-1] = metricsRow

    # Shift the index to accommodate the new row.
    finalDf.index = finalDf.index + 1

    # Sort the index to maintain the correct order.
    finalDf.sort_index(inplace=True)

    # Print the head of the final DataFrame.
    print(finalDf.head())

    # Construct the path to the new folder for all systems statistical analysis.
    newFolderName = os.path.join(baseDir, "AllSystemsStatisticalAnalysis")

    # Create the new folder if it does not exist.
    os.makedirs(newFolderName, exist_ok=True)

    # Construct the path to the top 1 each system CSV file.
    top1EachSystem = os.path.join(newFolderName, "Top1EachSystemForStatistics.csv")

    # Save the final DataFrame to the CSV file.
    finalDf.to_csv(top1EachSystem, index=False)

    # Construct the path to the top 1 each system LaTeX file.
    top1EachSystemLatex = os.path.join(newFolderName, "Top1EachSystemForStatistics.tex")

    # Open the LaTeX file for writing.
    with open(top1EachSystemLatex, "w") as f:
      # Write the final DataFrame as a LaTeX table to the file.
      f.write(finalDf.to_latex(index=False))

    # Extract data from the summary file.
    hist, names, metrics = ExtractDataFromSummaryFile(top1EachSystem)

    # Plot the metrics.
    PlotMetrics(
      hist=hist,
      names=names,
      metrics=metrics,
      factor=5,
      keyword="Summary",
      dpi=dpi,
      xTicksRotation=45,
      whichToPlot=[],
      fontSize=14,
      showFigures=False,
      storeInsideNewFolder=True,
      newFolderName=newFolderName,
      noOfPlotsPerRow=3,
      cmap="viridis",
      differentColors=True,
      fixedTicksColors=True,
      fixedTicksColor="black",
      extension=".pdf",
    )

    # Print a message indicating that performance plots were generated.
    print("\u2713 Performance plots generated.")

    # Print a message indicating the start of the statistical analysis report generation.
    print("\nGenerating statistical analysis report...")

    # Initialize an empty list for the overall report.
    overallReport = []

    # Iterate over each metric in the metrics list.
    for metric in metrics:
      # Iterate over each index and data in the hist list.
      for index, data in enumerate(hist):
        # Perform statistical analysis on the data.
        report = StatisticalAnalysis(
          data[metric]["Trials"],
          hypothesizedMean=data[metric]["Mean"],
          secondMetricList=None,
        )

        # Set the Type key in the report dictionary.
        report["Type"] = names[index]

        # Set the Metric key in the report dictionary.
        report["Metric"] = metric

        # Append the report to the overall report list.
        overallReport.append(report)

    # Create the report DataFrame from the overall report list.
    reportDF = pd.DataFrame(overallReport)

    # Construct the path to the statistical analysis report CSV file.
    reportCsvPath = os.path.join(newFolderName, "StatisticalAnalysisReport.csv")

    # Save the report DataFrame to the CSV file.
    reportDF.to_csv(reportCsvPath, index=False)

    # Print a message indicating that the statistical analysis report was saved.
    print(f"\u2713 Statistical analysis report saved: {reportCsvPath}")

  # Check if the current phase is REPORTING or ALL.
  if (currentPhase in ["REPORTING", "ALL"]):
    # Print a message indicating the start of the reporting phase.
    print(
      "Starting the reporting phase to generate comprehensive reports "
      "based on the best parameters and trial results..."
    )

    # Construct the path to the reporting folder.
    reportingFolder = os.path.join(baseDir, "Reporting")

    # Create the reporting folder if it does not exist.
    os.makedirs(reportingFolder, exist_ok=True)

    # Initialize an empty dictionary to collect per-system final history DataFrames.
    merged = {}

    # Iterate over each CSV file detected earlier to collect reporting artifacts.
    for file in csvFiles:
      # Print progress for the current file being processed.
      print(f"Processing file: {file}")

      # Derive the base filename without extension to locate experiment folders.
      baseName = os.path.splitext(file)[0]

      # Construct path to the experiment results folder for this dataset.
      experimentPath = os.path.join(baseDir, f"OptunaResults{baseName}")

      # Path to the testing results subfolder where FinalHistory CSV is expected.
      testingResultsPath = os.path.join(experimentPath, "TestingResults")

      # Store the cleaned final history DataFrame in a CSV file for reference.
      cleanedFinalHistoryFilePath = os.path.join(
        testingResultsPath,
        "CleanedSummaryOfTopExperiments.csv"
      )

      # Check if the cleaned final history file path exists.
      if (not os.path.exists(cleanedFinalHistoryFilePath)):
        # Raise a ValueError if the file is not found.
        raise ValueError(f"\u2717 Cleaned summary CSV not found at expected path: {cleanedFinalHistoryFilePath}")

      # Load the cleaned summary CSV which contains the final history for this system.
      finalHistoryDf = pd.read_csv(cleanedFinalHistoryFilePath)

      # Store the DataFrame in the merged mapping using the system name from mapping.
      merged[mapping[baseName]] = finalHistoryDf

      # Print a message indicating that the cleaned summary was loaded.
      print(f"\u2713 Loaded cleaned summary for {mapping[baseName]} from: {cleanedFinalHistoryFilePath}")

    # Initialize an empty DataFrame for the merged results.
    mergedDf = pd.DataFrame()

    # Iterate over the merged mapping and stack DataFrames together with a System column.
    for system, df in merged.items():
      # Make a defensive copy of the DataFrame to avoid side effects on the original.
      df = df.copy()

      # Add a column that identifies which system the row belongs to.
      df["System"] = system

      # Concatenate the current system's DataFrame into the accumulating merged DataFrame.
      mergedDf = pd.concat([mergedDf, df], ignore_index=True)

    # Reorder the columns to have System as the first column.
    cols = mergedDf.columns.tolist()
    cols = ["System"] + [col for col in cols if (col != "System")]
    mergedDf = mergedDf[cols]

    # Construct the path to the merged report file.
    mergedReportFile = os.path.join(reportingFolder, "AllSystemsMergedTestingResultsSummary.csv")

    # Save the merged DataFrame to a CSV file for comparison.
    mergedDf.to_csv(mergedReportFile, index=False)

    # Print where the merged CSV was written.
    print(f"\u2713 Merged testing results summary saved to: {mergedReportFile}")

    # Construct the path to the merged LaTeX file.
    mergedLatexFile = os.path.join(reportingFolder, "AllSystemsMergedTestingResultsSummary.tex")

    # Open the merged LaTeX file for writing.
    with open(mergedLatexFile, "w") as f:
      # Write the merged DataFrame as a LaTeX table with fixed float formatting.
      f.write(mergedDf.to_latex(index=False, float_format="%.2f"))

    # Print a message indicating that the merged testing results summary was saved as a LaTeX table.
    print(f"\u2713 Merged testing results summary saved as LaTeX table to: {mergedLatexFile}")

    # Initialize an empty dictionary for the final summary.
    finalSummary = {}

    # Iterate again over input CSV files to assemble trial-history reports for each system.
    for file in csvFiles:
      # Print the filename being processed for trial-history reporting.
      print(f"Processing file: {file}")

      # Extract base name again for folder path construction.
      baseName = os.path.splitext(file)[0]

      # Build the experiment path for this dataset.
      experimentPath = os.path.join(baseDir, f"OptunaResults{baseName}")

      # Path to the trial results subfolder.
      refinedSummaryPath = os.path.join(experimentPath, "TrialResults", "RefinedSummary.csv")

      # Check if the refined summary path exists.
      if (not os.path.exists(refinedSummaryPath)):
        # Raise a ValueError if the file is not found.
        raise ValueError(f"\u2717 Refined summary CSV not found at expected path: {refinedSummaryPath}")

      # Load the refined summary CSV which contains the trial history for this system.
      trialHistoryDf = pd.read_csv(refinedSummaryPath)

      # Store the trial history DataFrame in the final summary dictionary.
      finalSummary[mapping[baseName]] = trialHistoryDf

      # Print a message indicating that the trial history summary was loaded.
      print(f"\u2713 Loaded trial history summary for {mapping[baseName]} from: {refinedSummaryPath}")

    # Initialize an empty DataFrame for the final summary.
    finalSummaryDf = pd.DataFrame()

    # Iterate over the final summary dictionary.
    for system, df in finalSummary.items():
      # Create a copy to avoid modifying the original.
      df = df.copy()

      # Add a column for the system name.
      df["System"] = system

      # Concatenate into the final summary DataFrame.
      finalSummaryDf = pd.concat(
        [finalSummaryDf, df],
        ignore_index=True
      )

    # Reorder columns to have System first for readability.
    cols = finalSummaryDf.columns.tolist()
    cols = ["System"] + [col for col in cols if (col != "System")]
    finalSummaryDf = finalSummaryDf[cols]

    # Construct the path to the final summary report file.
    finalSummaryReportFile = os.path.join(reportingFolder, "AllSystemsMergedTrialsHistorySummary.csv")

    # Save the final summary DataFrame to CSV for comparison.
    finalSummaryDf.to_csv(finalSummaryReportFile, index=False)

    # Print a message indicating that the all systems merged trials history summary was saved.
    print(f"\u2713 All systems merged trials history summary saved to: {finalSummaryReportFile}")

    # Construct the path to the final summary LaTeX file.
    finalSummaryLatexFile = os.path.join(reportingFolder, "AllSystemsMergedTrialsHistorySummary.tex")

    # Open the final summary LaTeX file for writing.
    with open(finalSummaryLatexFile, "w") as f:
      # Write the final summary DataFrame as a LaTeX table.
      f.write(finalSummaryDf.to_latex(index=False, float_format="%.2f"))

    # Print a message indicating that the all systems merged trials history summary was saved as a LaTeX table.
    print(f"\u2713 All systems merged trials history summary saved as LaTeX table to: {finalSummaryLatexFile}")

    # Group by System and Model to get mean and std for each combination of system and model.
    finalSummaryStatisticsDf = finalSummaryDf.groupby(["System", "Model"]).agg(["mean", "std"])

    # Construct the path to the final summary statistics report file.
    finalSummaryStatisticsReportFile = os.path.join(
      reportingFolder,
      "AllSystemsMergedTrialsHistorySummaryStatistics.csv"
    )

    # Save the final summary statistics DataFrame to the report file.
    finalSummaryStatisticsDf.to_csv(finalSummaryStatisticsReportFile)

    # Print a message indicating that the all systems merged trials history summary statistics was saved.
    print(f"\u2713 All systems merged trials history summary statistics saved to: {finalSummaryStatisticsReportFile}")

    # Construct the path to the final summary statistics LaTeX file.
    finalSummaryStatisticsLatexFile = os.path.join(
      reportingFolder,
      "AllSystemsMergedTrialsHistorySummaryStatistics.tex"
    )

    # Open the final summary statistics LaTeX file for writing.
    with open(finalSummaryStatisticsLatexFile, "w") as f:
      # Write the final summary statistics DataFrame as a LaTeX table.
      f.write(finalSummaryStatisticsDf.to_latex(float_format="%.2f"))

    # Print a message indicating that the all systems merged trials history summary statistics was saved as a LaTeX table.
    print(
      f"\u2713 All systems merged trials history summary statistics saved as LaTeX table to: "
      f"{finalSummaryStatisticsLatexFile}"
    )

    # Get the index of the row with the max mean accuracy for each system.
    top1DIds = finalSummaryStatisticsDf["Accuracy"]["mean"].groupby(level=0).idxmax()

    # Select the top-1 in each system/model combination based on the mean of the main performance metric.
    top1Df = finalSummaryStatisticsDf.loc[top1DIds].reset_index()

    # Construct the path to the top 1 report file.
    top1ReportFile = os.path.join(reportingFolder, "AllSystemsMergedTrialsHistoryTop1Summary.csv")

    # Save the top 1 DataFrame to the report file.
    top1Df.to_csv(top1ReportFile, index=False)

    # Print a message indicating that the all systems merged trials history top-1 summary was saved.
    print(f"\u2713 All systems merged trials history top-1 summary saved to: {top1ReportFile}")

    # Construct the path to the top 1 LaTeX file.
    top1LatexFile = os.path.join(reportingFolder, "AllSystemsMergedTrialsHistoryTop1Summary.tex")

    # Open the top 1 LaTeX file for writing.
    with open(top1LatexFile, "w") as f:
      # Write the top 1 DataFrame as a LaTeX table.
      f.write(top1Df.to_latex(float_format="%.2f"))

    # Print a message indicating that the all systems merged trials history top-1 summary was saved as a LaTeX table.
    print(f"\u2713 All systems merged trials history top-1 summary saved as LaTeX table to: {top1LatexFile}")

    # Print a final message to indicate the entire reporting phase is done.
    print("\u2713 Reporting phase completed.")

  # Check if the current phase is EXPLAINABILITY or ALL.
  if (currentPhase in ["EXPLAINABILITY", "ALL"]):
    # Print a message indicating the start of the explainability phase.
    print(
      "Starting the explainability phase to generate insights and explanations "
      "for the best models and parameters identified in previous phases..."
    )

    # Set the base directory for the explainability phase.
    baseDir = baseDir

    # Iterate over each CSV file in the list.
    for file in csvFiles:
      # Print the name of the file being processed.
      print(f"Processing file: {file}")

      # Extract base name again for folder path construction.
      baseName = os.path.splitext(file)[0]

      # Build the experiment path for this dataset.
      experimentPath = os.path.join(baseDir, f"OptunaResults{baseName}")

      # Construct the path to the CSV name file.
      csvName = os.path.join(experimentPath, "OptunaBestParams.csv")

      # Initialize the SHAPExplainer.
      explainer = SHAPExplainer(
        baseDir=baseDir,
        experimentFolderName=experimentPath,
        testFilename=file,
        targetColumn=targetColumn,
        pickleFilePath=None,
        shapStorageKeyword="ShapResults",
        dpi=dpi,
        csvName=csvName,
      )

      # Load the model and data for the explainer.
      explainer.LoadModelAndData(maxNoRecords=500)

      # Compute the SHAP values.
      explainer.ComputeShapValues()

      # Make predictions using the explainer.
      explainer.MakePredictions()

      # Visualize the explanations.
      explainer.VisualizeExplanations(
        instanceIndex=0,
        categoryToExplain="all",
        noOfRecords=500,
        noOfFeatures=10,
      )

    # Print a message indicating that the explainability phase is completed.
    print("\u2713 Explainability phase completed.")
