# final pictures of the men in the default pose, all from one Blender: Q=lead bash finals.sh [names] -> look/fi_<name>_{front,quarter,side,back,face,feet,heels,waist,hands}.png
cd "$(dirname "$0")"
Q=${Q:-lead}; N=${@:-usa russia ottoman lakota qing}
one() { # name height centre size face hands more
  local h=$2 z=$3 s=$4 n=900x900
  python show.py $1.py --old --size $s --samples 48 --fine 1.3 --queue $Q --shots "stand:0" --many "fi_$1_front=-10:3:$h:3,0,$z;fi_$1_quarter=38:4:$h:3,0,$z;fi_$1_side=-88:3:$h:3,0,$z;fi_$1_back=170:3:$h:3,0,$z;fi_$1_face=$5:$n;fi_$1_feet=-28:16:56:6,0,16:$n;fi_$1_heels=152:14:50:0,0,14:$n;fi_$1_waist=168:4:66:0,0,112:$n;fi_$1_hands=$6:$n$7" 2>&1 | grep "SHEET\|rror\|line \|FAILED\|built\|DRESSED"
}
for n in $N; do case $n in
 usa) one usa 232 105 800x1200 "-24:1:44:5,0,163" "-8:4:52:20,0,130" ";now_waist=170:3:92:0,0,118:760x940;now_feet=-10:3:98:3,0,41:600x774";;
 russia) one russia 262 121 800x1200 "-24:1:46:5,0,164" "10:4:56:22,4,120";;
 ottoman) one ottoman 232 105 1100x1200 "-24:1:48:5,0,166" "-10:4:70:22,0,112";;
 lakota) one lakota 236 107 900x1200 "-24:1:50:5,0,164" "-10:4:64:22,0,118";;
 qing) one qing 236 107 900x1200 "-14:1:48:5,0,164" "20:4:56:20,38,108";;
esac; done; echo FINALS DONE $N
