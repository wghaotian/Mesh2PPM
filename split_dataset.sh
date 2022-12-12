dataset_dir='/Volumes/SONICOM/data_full'
dataset_out_dir='/Volumes/SONICOM/data'
all_fileIDs=$(ls $dataset_dir | grep 'ppm_params' | cut -c 12- | rev | cut -c 5- | rev)
train_ids=$(echo $all_fileIDs | tr ' ' '

'  | head -n 8000)
test_ids=$(echo $all_fileIDs | tr ' ' '

' | tail -n 2000)
val_ids=$(echo $train_ids | tr ' ' '

' | tail -n 800)
train_ids=$(echo $train_ids | tr ' ' '

' | head -n 7200)


mkdir -p "$dataset_out_dir/train"
mkdir -p "$dataset_out_dir/val"
mkdir -p "$dataset_out_dir/test"


for fileID in $train_ids; do
    for file in $(ls $dataset_dir | grep "$fileID"); do
        mv "$dataset_dir/$file" "$dataset_out_dir/train"
    done
done
for fileID in $val_ids; do
    for file in $(ls $dataset_dir | grep "$fileID"); do
        mv "$dataset_dir/$file" "$dataset_out_dir/val"
    done
done
for fileID in $test_ids; do
    for file in $(ls $dataset_dir | grep "$fileID"); do
        mv "$dataset_dir/$file" "$dataset_out_dir/test"
    done
done