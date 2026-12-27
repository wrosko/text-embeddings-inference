import numpy as np, wave
D='/tmp/claude-1000/-home-klistertips-projects/5d3a4c80-469d-4cc7-a656-f5ef19588bba/scratchpad/fixtures-rs/'
w=wave.open(D+'audio.wav'); raw=w.readframes(w.getnframes())
pcm=np.frombuffer(raw,dtype='<i2').astype(np.float64)/32768.0
FL,HL,NFFT,NMEL,SR=320,160,512,128,16000
hz2mel=lambda f:2595.0*np.log10(1.0+f/700.0); mel2hz=lambda m:700.0*(10.0**(m/2595.0)-1.0)
mf=np.linspace(hz2mel(0.0),hz2mel(8000.0),NMEL+2); ff=mel2hz(mf)
fftf=np.linspace(0,SR//2,NFFT//2+1); d=np.diff(ff)
sl=np.expand_dims(ff,0)-np.expand_dims(fftf,1)
MB=np.maximum(0.0,np.minimum(-sl[:,:-2]/d[:-1], sl[:,2:]/d[1:]))
WIN=np.hanning(FL+1)[:-1]
pad=FL//2; sig=np.concatenate([np.zeros(pad),pcm]); nf=(len(sig)-(FL+1))//HL+1
exp=np.fromfile(D+'audio_input_features.bin',dtype='<f4').reshape(nf,NMEL).astype(np.float64)

mag64=np.zeros((nf,257)); mag32=np.zeros((nf,257)); peak=np.zeros(nf)
for i in range(nf):
    fr=sig[i*HL:i*HL+FL]*WIN
    mag64[i]=np.abs(np.fft.rfft(fr,n=NFFT))
    mag32[i]=np.abs(np.fft.rfft(fr.astype(np.float32),n=NFFT)).astype(np.float32)
    peak[i]=mag64[i].max()
mel64=mag64@MB; f64=np.log(mel64+1e-3)
melexp=np.exp(exp)-1e-3
dmel=melexp-mel64                              # signed mel-energy error of the fixture
dlog=exp-f64

print('--- fixture vs f64 oracle, log domain ---')
print('max|dlog|=%.4e mean|dlog|=%.4e  mean signed dlog=%.4e'%(np.abs(dlog).max(),np.abs(dlog).mean(),dlog.mean()))
print('--- mel-energy domain ---')
print('max|dmel|=%.4e  mean signed=%.4e  std=%.4e'%(np.abs(dmel).max(),dmel.mean(),dmel.std()))
# is |dmel| flat in mel energy (additive noise) or proportional (scale error)?
for lo,hi in [(0,1e-5),(1e-5,1e-4),(1e-4,1e-3),(1e-3,1e-2),(1e-2,1),(1,1e3)]:
    m=(mel64>=lo)&(mel64<hi)
    if m.sum(): print('  mel in [%-7.0e,%-7.0e) n=%6d  mean|dmel|=%.3e  mean|rel|=%.3e'%(lo,hi,m.sum(),np.abs(dmel[m]).mean(),np.abs(dmel[m]/np.maximum(mel64[m],1e-30)).mean()))
# compare against the noise floor implied by float32 arithmetic
print('--- float32 noise budget ---')
print('frame peak |X| median=%.3f max=%.3f'%(np.median(peak),peak.max()))
dm32=np.abs(mag32-mag64)
print('numpy f32 vs f64 |X| error: max=%.3e mean=%.3e'%(dm32.max(),dm32.mean()))
print('fixture-implied |X|-scale error (dmel/filter_area): max=%.3e'%(np.abs(dmel).max()/MB.sum(0).max()))
# correlation of |dmel| with the frame's peak magnitude -> signature of FFT roundoff
fp=np.repeat(peak[:,None],NMEL,1)
print('corr(|dmel|, frame_peak)=%.3f'%np.corrcoef(np.abs(dmel).ravel(),fp.ravel())[0,1])
print('mean |dmel| / (eps32*frame_peak) = %.3f'%np.mean(np.abs(dmel)/(np.finfo(np.float32).eps*fp)))
# high-energy elements only: how good is parity there?
for t in [1e-2,1e-1,1.0]:
    m=mel64>t
    print('log-domain parity where mel>%g (n=%d): max=%.3e mean=%.3e'%(t,m.sum(),np.abs(dlog[m]).max(),np.abs(dlog[m]).mean()))
# constant-scale hypothesis (32767 vs 32768)
m=mel64>1.0
print('mean signed dlog where mel>1: %.4e  (1/32767 vs 1/32768 would give +6.1e-05)'%dlog[m].mean())

print('\n=== Rician-bias corroboration: signed mel-energy error by energy bucket ===')
for lo,hi in [(0,1e-5),(1e-5,1e-4),(1e-4,1e-3),(1e-3,1e-2),(1e-2,1),(1,1e3)]:
    m=(mel64>=lo)&(mel64<hi)
    if m.sum():
        s=dmel[m]
        print('  mel[%-7.0e,%-7.0e) n=%6d  mean_signed=%+.3e  frac_positive=%.3f'%(lo,hi,m.sum(),s.mean(),(s>0).mean()))
eps=np.finfo(np.float32).eps
print('\nfixture-implied |X| err = %.3e = %.2f ulp of frame peak (%.2f)'%(np.abs(dmel).max()/MB.sum(0).max(), (np.abs(dmel).max()/MB.sum(0).max())/(eps*peak.max()), peak.max()))
print('numpy f32 |X| err       = %.3e = %.2f ulp of frame peak'%(dm32.max(), dm32.max()/(eps*peak.max())))
print('\nmax filter column sum (widest filter area):', MB.sum(0).max())
