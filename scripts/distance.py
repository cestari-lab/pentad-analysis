import argparse
import os
import json
import cv2
import numpy as np
import pandas as pd
import cooler
from cooltools import numutils
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
matplotlib.use('Agg')
import seaborn as sns
sns.set_context('poster')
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

def get_area_type(interval_1, interval_2, intervals_A, intervals_B):
    t1 = tuple(interval_1)
    t2 = tuple(interval_2)
    intervals_A_tuples = [tuple(x) for x in intervals_A]
    intervals_B_tuples = [tuple(x) for x in intervals_B]
    if (t1 in intervals_A_tuples and t2 in intervals_B_tuples) or \
       (t1 in intervals_B_tuples and t2 in intervals_A_tuples):
        return('AB')
    elif (t1 in intervals_A_tuples and t2 in intervals_A_tuples):
        return('A')
    elif (t1 in intervals_B_tuples and t2 in intervals_B_tuples):
        return('B')

def area_dimensions_are_large_enough(img, min_dimension):
    return(len(img) >= min_dimension and len(img[0]) >= min_dimension)

def area_has_enough_data(img, max_zeros_fraction):
    return(len(np.where(img.ravel() == 0)[0]) < max_zeros_fraction * len(img.ravel()))

def area_is_close_enough(intervals_1, intervals_2, matrix_size, cutoff):
    return(np.mean(intervals_2) < np.mean(intervals_1) + cutoff * matrix_size)

def get_distance_index(intervals_1, intervals_2, distance_intervals, resolution):
    index    = 0
    distance = (np.mean(intervals_2) - np.mean(intervals_1)) * resolution
    while index < len(distance_intervals) and distance > distance_intervals[index]:
        index += 1
    return(index)

def area_is_at_diagonal(i, j):
    return(i == j)

#############################################
# Auto-detect whether cooler is pre-normalized
#############################################

def is_prenormalized(clr):
    """
    Return True if the cooler has no balancing weights stored,
    meaning the matrix is already normalized/scaled and the
    observed-over-expected step must be skipped.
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
parser.add_argument('--max_zeros', default = 0.5, type = float, required = False,
                    help = 'Maximum fraction of bins with zero contacts in an area')
parser.add_argument('--cutoff', default = 0.75, type = float, required = False,
                    help = 'Maximum distance between two intervals in chromosome fractions')
parser.add_argument('--distances', nargs = '+', type = int, required = True,
                    help = 'Distance boundaries in Mb separated by space. For example, 10 100 will give <10 Mb, 10-100 Mb, >100 Mb. Should be the last argument passed')
parser.add_argument('--excl_chrms', default='Y,M,MT', type = str, required = False,
                    help = 'Chromosomes to exclude from analysis')
parser.add_argument('--out_pref', default = 'pentad_distance', type = str, required = False,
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

rescale_size       = args.rescale_size
min_dimension      = args.min_dimension
max_zeros          = args.max_zeros
distance_cutoff    = args.cutoff
distance_intervals = [i * 10**6 for i in args.distances]
excl_chrms         = args.excl_chrms.split(',')
excl_chrms         = excl_chrms + ['chr' + chrm for chrm in excl_chrms]
out_pref           = args.out_pref

print('Running cis-by-distance pentad calculation for {} with {}'.format(cool_file, comp_signal))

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
resolution  = c.info['bin-size']

# Auto-detect normalization status
prenormalized = is_prenormalized(c)
if prenormalized:
    print('Auto-detected: pre-normalized/scaled matrix (skipping observed-over-expected)')
else:
    print('Auto-detected: raw matrix (applying observed-over-expected)')

#############################################
# Prepare distance interval titles
#############################################

interval_number = len(distance_intervals) + 1
distance_titles = []
distance_titles.append('<{} Mb'.format(distance_intervals[0] / 10**6))
distance_titles.append('>{} Mb'.format(distance_intervals[-1] / 10**6))

if interval_number > 2:
    for i in range(interval_number - 2):
        distance_titles.insert(i + 1, '{}-{} Mb'.format(distance_intervals[i] / 10**6,
                                                         distance_intervals[i+1] / 10**6))

#############################################
# Calculate average compartment
#############################################

print('Processing cis data by distance...')
average_compartment = {i: [[], [], []] for i in distance_titles}
areas_stats         = {i: [[0], [0], [0]] for i in distance_titles}

for chromosome in chromosomes:
    print('\tChromosome {}...'.format(chromosome))

    eigenvector = open_eigenvector(comp_signal, chromosome, column)
    comp_A_index, comp_B_index, zero_bins = get_compartment_bins(eigenvector)
    intervals_A, intervals_B, intervals_zero = get_compartment_intervals(comp_A_index,
                                                                         comp_B_index,
                                                                         zero_bins)

    # FIX: Use sorted() with key instead of np.sort() — intervals are ragged
    # lists of unequal length, which np.sort() cannot handle (inhomogeneous shape).
    all_intervals = sorted(intervals_A + intervals_B + intervals_zero, key=lambda x: x[0])

    if prenormalized:
        # Pre-normalized: load raw pixel values as-is, skip O/E
        matrix = c.matrix(balance=False, sparse=True).fetch(chromosome).toarray()
        matrix = np.nan_to_num(matrix)
    else:
        # Raw counts: fetch and apply observed-over-expected
        matrix = c.matrix(balance=False, sparse=True).fetch(chromosome).toarray()
        matrix = np.nan_to_num(matrix)
        matrix, *other = numutils.observed_over_expected(matrix)

    for i in range(0, len(all_intervals)):
        for j in range(i, len(all_intervals)):
            if not area_is_at_diagonal(i, j):
                area = get_area_from_matrix(matrix, all_intervals[i], all_intervals[j])

                if area_dimensions_are_large_enough(area, min_dimension) and \
                   area_has_enough_data(area, max_zeros) and \
                   area_is_close_enough(all_intervals[i], all_intervals[j],
                                        len(matrix), distance_cutoff):

                    area_resized = resize_area(area, rescale_size)
                    area_type    = get_area_type(all_intervals[i], all_intervals[j],
                                                 intervals_A, intervals_B)

                    index = get_distance_index(all_intervals[i], all_intervals[j],
                                               distance_intervals, resolution)

                    if area_type == 'A':
                        average_compartment[distance_titles[index]][0].append(area_resized)
                    elif area_type == 'B':
                        average_compartment[distance_titles[index]][1].append(area_resized)
                    elif area_type == 'AB':
                        average_compartment[distance_titles[index]][2].append(area_resized)

    for i in distance_titles:
        for j in range(3):
            areas_stats[i][j].append(len(average_compartment[i][j]) - np.sum(areas_stats[i][j]))

for i in distance_titles:
    average_compartment[i] = [np.nanmedian(x, axis=0) for x in average_compartment[i]]

print('Average compartment by distance calculated!')

#############################################
# Save output
#############################################

output = {
    'data'  : {},
    'stats' : {},
    'type'  : 'dist'
}

row_titles = ['A', 'B', 'AB']
for title in distance_titles:
    output['data'][title]  = {row: average_compartment[title][i].tolist()
                               for row, i in zip(row_titles, range(3))}
    output['stats'][title] = {row: int(np.sum(areas_stats[title][i]))
                               for row, i in zip(row_titles, range(3))}

with open(out_pref + '.json', 'w') as w:
    json.dump(output, w)

print('Output saved!')
