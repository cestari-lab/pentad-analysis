import argparse
import os
import json
import cv2
import numpy as np
import pandas as pd
import multiprocess as mp
import cooler
from cooltools import expected_trans
import warnings
warnings.filterwarnings('ignore')

#############################################
# Compartment signal processing functions
#############################################

def open_eigenvector(bedgraph_file, chromosome, column = None):
    if column == None:
        signal = pd.read_csv(bedgraph_file, header = 0, sep = '\t', names = ['chrom', 'start', 'end', 'PC1'])
        signal['chrom'] = [str(x) for x in signal['chrom'].values]
        return(list(signal[signal['chrom'] == str(chromosome)]['PC1'].values))
    else:
        signal = pd.read_csv(bedgraph_file, header = 0, sep = '\t')
        signal['chrom'] = [str(x) for x in signal['chrom'].values]
        return(list(signal[signal['chrom'] == str(chromosome)][column].values))

def get_compartment_bins(eigenvector):
    compartment_A = [ind for (ind, eig) in zip(np.arange(len(eigenvector)), eigenvector) if eig > 0]
    compartment_B = [ind for (ind, eig) in zip(np.arange(len(eigenvector)), eigenvector) if eig < 0]
    zero_bins     = [ind for (ind, eig) in zip(np.arange(len(eigenvector)), eigenvector) if eig == 0]
    return(compartment_A, compartment_B, zero_bins)

def calculate_intervals_from_range(list_range):
    list_range = list(list_range)
    intervals = []
    for idx, item in enumerate(list_range):
        if not idx or item-1 != intervals[-1][-1]:
            intervals.append([item])
        else:
            intervals[-1].append(item)
    return(intervals)

def get_compartment_intervals(compartment_A, compartment_B, zero_bins):
    intervals_A    = calculate_intervals_from_range(compartment_A)
    intervals_B    = calculate_intervals_from_range(compartment_B)
    intervals_zero = calculate_intervals_from_range(zero_bins)
    return(intervals_A, intervals_B, intervals_zero)

#############################################
# Hi-C map areas processing functions
#############################################

def get_area_from_matrix(matrix, intervals_list_1, intervals_list_2):
    return(matrix[np.ix_(intervals_list_1, intervals_list_2)])

def resize_area(img, bin_size):
    img_max = max(img.ravel())
    if img_max == 0:
        return np.zeros((bin_size, bin_size))
    img_resized = cv2.resize(img * 255 / img_max, (bin_size, bin_size))
    img_resized = img_resized / 255 * img_max
    return(img_resized)

def get_area_type(interval_1, interval_2,
                  intervals_A1, intervals_B1,
                  intervals_A2, intervals_B2):
    t1 = tuple(interval_1)
    t2 = tuple(interval_2)
    if (t1 in intervals_A1 and t2 in intervals_B2) or \
       (t1 in intervals_B1 and t2 in intervals_A2):
        return('AB')
    elif (t1 in intervals_A1 and t2 in intervals_A2):
        return('A')
    elif (t1 in intervals_B1 and t2 in intervals_B2):
        return('B')

def area_dimensions_are_large_enough(img, min_dimension):
    return(len(img) >= min_dimension and len(img[0]) >= min_dimension)

def area_has_enough_data(img, max_zeros_fraction):
    return(len(np.where(img.ravel() == 0)[0]) < max_zeros_fraction * len(img.ravel()))

#############################################
# Auto-detect whether cooler is pre-normalized
#############################################

def is_prenormalized(clr):
    """
    Return True if the cooler has no balancing weights stored,
    meaning the matrix is already normalized/scaled and the
    trans-expected step must be skipped.
    """
    bins = clr.bins()[:]
    return 'weight' not in bins.columns or bins['weight'].isna().all()

#############################################
# Parse arguments
#############################################

parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)

parser.add_argument('cool_file', type = str,
                    help = 'Path to the cool file with Hi-C matrix')
parser.add_argument('comp_signal', type = str,
                    help = 'Path to the bedGraph file with compartment signal. Use the \'::\' syntax to specify a column name')
parser.add_argument('--rescale_size', default = 33, type = int, required = False,
                    help = 'Size to rescale all areas in average compartment')
parser.add_argument('--min_dimension', default = 3, type = int, required = False,
                    help = 'Minimum dimension of an area (in genomic bins)')
parser.add_argument('--max_zeros', default = 0.1, type = float, required = False,
                    help = 'Maximum fraction of bins with zero contacts in an area')
parser.add_argument('--center_width', default = 0.6, type = float, required = False,
                    help = 'Size of the central fragment for background signal')
parser.add_argument('--excl_chrms', default = 'Y,M,MT', type = str, required = False,
                    help = 'Chromosomes to exclude from analysis')
parser.add_argument('--out_pref', default = 'pentad_trans', type = str, required = False,
                    help='Prefix for the output files')

args = parser.parse_args()

cool_file = args.cool_file
if '::' in cool_file:
    cool_file_path = cool_file[:cool_file.find('::')]
else:
    cool_file_path = cool_file
comp_signal = args.comp_signal.split('::')
if len(comp_signal) == 2:
    column = comp_signal[1]
else:
    column = None
comp_signal = comp_signal[0]

rescale_size  = args.rescale_size
min_dimension = args.min_dimension
max_zeros     = args.max_zeros
center_width  = args.center_width
excl_chrms    = args.excl_chrms.split(',')
excl_chrms    = excl_chrms + ['chr' + chrm for chrm in excl_chrms]
out_pref      = args.out_pref

print('Quantifying trans pentad compartment strength for {} with {}'.format(cool_file, comp_signal))

#############################################
# Read files
#############################################

if not os.path.isfile(cool_file_path):
    raise FileExistsError("cool file with Hi-C matrix doesn't exist")
if not os.path.isfile(comp_signal):
    raise FileExistsError("bedGraph file with compartment signal doesn't exist")

c = cooler.Cooler(cool_file)
chromosomes = c.chroms()[:]['name'].values
chromosomes = [chrm for chrm in chromosomes if chrm not in excl_chrms]
chromsizes  = c.chroms()[:][c.chroms()[:]['name'].map(lambda x: x in chromosomes)].set_index('name')
resolution  = c.info['bin-size']

# Auto-detect normalization status
prenormalized = is_prenormalized(c)
if prenormalized:
    print('Auto-detected: pre-normalized/scaled matrix (skipping trans-expected normalization)')
else:
    print('Auto-detected: raw matrix (applying trans-expected normalization)')

#############################################
# Prepare trans expected values (raw mode only)
#############################################

if not prenormalized:
    trans_df = expected_trans(c)
    print('Trans-expected values calculated!')
else:
    trans_df = None

# Pre-compute center crop indices once
x1 = int(np.round(rescale_size * (1 - center_width) / 2))
x2 = rescale_size - x1

#############################################
# Pre-load all eigenvectors and intervals
#############################################

print('Processing trans data...')
compartment_strength = [[], []]

eigenvectors   = {}
intervals_A    = {}
intervals_B    = {}
intervals_zero = {}
all_intervals  = {}
# Pre-convert to tuple lists for O(1) membership testing in get_area_type
intervals_A_tuples = {}
intervals_B_tuples = {}

for chrm in chromosomes:
    eigenvectors[chrm] = open_eigenvector(comp_signal, chrm, column)
    comp_A_index, comp_B_index, zero_bins = get_compartment_bins(eigenvectors[chrm])
    intervals_A[chrm], intervals_B[chrm], intervals_zero[chrm] = get_compartment_intervals(
        comp_A_index, comp_B_index, zero_bins)

    # FIX: Use sorted() with key instead of np.sort() — intervals are ragged
    # lists of unequal length, which np.sort() cannot handle (inhomogeneous shape).
    all_intervals[chrm] = sorted(
        intervals_A[chrm] + intervals_B[chrm] + intervals_zero[chrm],
        key=lambda x: x[0])

    intervals_A_tuples[chrm] = [tuple(x) for x in intervals_A[chrm]]
    intervals_B_tuples[chrm] = [tuple(x) for x in intervals_B[chrm]]

#############################################
# Main loop over trans chromosome pairs
#############################################

index = []
for first_idx in range(len(chromosomes)):

    print('\tChromosome {} trans pairs...'.format(chromosomes[first_idx]))

    for second_idx in range(first_idx + 1, len(chromosomes)):

        chrm1 = chromosomes[first_idx]
        chrm2 = chromosomes[second_idx]
        index.append('{}-{}'.format(chrm1, chrm2))

        if prenormalized:
            # Pre-normalized: load raw pixel values as-is, skip trans-expected division
            matrix = c.matrix(balance=False, sparse=True).fetch(chrm1, chrm2).toarray()
            matrix = np.nan_to_num(matrix)
        else:
            # Raw: apply balancing weights + divide by trans-expected
            matrix = c.matrix(balance=True, sparse=True).fetch(chrm1, chrm2).toarray()
            matrix = np.nan_to_num(matrix) / trans_df[
                (trans_df['region1'] == chrm1) &
                (trans_df['region2'] == chrm2)
            ]['balanced.avg'].values[0]

        average_compartment = [[], [], []]

        for i in range(len(all_intervals[chrm1])):
            for j in range(len(all_intervals[chrm2])):
                area = get_area_from_matrix(matrix,
                                            all_intervals[chrm1][i],
                                            all_intervals[chrm2][j])

                if area_dimensions_are_large_enough(area, min_dimension) and \
                   area_has_enough_data(area, max_zeros):

                    area_resized = resize_area(area, rescale_size)
                    area_type    = get_area_type(
                        all_intervals[chrm1][i], all_intervals[chrm2][j],
                        intervals_A_tuples[chrm1], intervals_B_tuples[chrm1],
                        intervals_A_tuples[chrm2], intervals_B_tuples[chrm2])

                    if area_type == 'A':
                        average_compartment[0].append(area_resized)
                    elif area_type == 'B':
                        average_compartment[1].append(area_resized)
                    elif area_type == 'AB':
                        average_compartment[2].append(area_resized[x1:x2, x1:x2])

        average_compartment = [np.nanmedian(x, axis=0) if len(x) > 0 else None
                                for x in average_compartment]

        # Only record strength if AB background is valid and non-zero
        ab_bg = average_compartment[2]
        if ab_bg is None or np.nanmean(ab_bg) == 0:
            print('\t  WARNING: No valid AB background for {}-{}, skipping.'.format(chrm1, chrm2))
            compartment_strength[0].append(np.nan)
            compartment_strength[1].append(np.nan)
        else:
            bg_mean = np.nanmean(ab_bg)
            for i in range(2):
                val = average_compartment[i]
                compartment_strength[i].append(
                    np.nanmean(val) / bg_mean if val is not None else np.nan)

print('Compartment strength in trans calculated!')

#############################################
# Save output
#############################################

strength_titles = ['A', 'B']
output = pd.DataFrame(data    = np.array(compartment_strength).T,
                      columns = strength_titles,
                      index   = index)
output.to_csv(out_pref + '.tsv', sep='\t')

print('Output saved!')
