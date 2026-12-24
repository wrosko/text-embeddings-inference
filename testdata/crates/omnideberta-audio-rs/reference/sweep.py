import numpy as np, wave
D='/tmp/claude-1000/-home-klistertips-projects/5d3a4c80-469d-4cc7-a656-f5ef19588bba/scratchpad/fixtures-rs/'
w=wave.open(D+'audio.wav'); pcm=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2')
FL,HL,NFFT,NMEL,SR=320,160,512,128,16000
hz2mel=lambda f:2595.0*np.log10(1.0+f/700.0); mel2hz=lambda m:700.0*(10.0**(m/2595.0)-1.0)
ff=mel2hz(np.linspace(hz2mel(0.0),hz2mel(8000.0),NMEL+2))
fftf=np.linspace(0,SR//2,NFFT//2+1); dd=np.diff(ff)
sl=np.expand_dims(ff,0)-np.expand_dims(fftf,1)
MB64=np.maximum(0.0,np.minimum(-sl[:,:-2]/dd[:-1], sl[:,2:]/dd[1:]))
MB32=MB64.astype(np.float32)
W64=np.hanning(FL+1)[:-1]; W32=W64.astype(np.float32)
x64=pcm.astype(np.float64)/32768.0
pad=FL//2; nf=199
exp=np.fromfile(D+'audio_input_features.bin',dtype='<f4').reshape(nf,NMEL).astype(np.float64)

def pipe(win,mb,fftdt,matdt):
    sig=np.concatenate([np.zeros(pad),x64])
    out=np.zeros((nf,NMEL))
    for i in range(nf):
        fr=(sig[i*HL:i*HL+FL]*win).astype(fftdt)
        mag=np.abs(np.fft.rfft(fr,n=NFFT))
        out[i]=np.log(mag.astype(matdt)@mb.astype(matdt)+matdt(1e-3))
    return out

variants={
 'A f32 win/bank, f32 fft, f32 mat (literal torch)': pipe(W32,MB32,np.float32,np.float32),
 'B f32 win/bank, f64 fft, f64 mat'                : pipe(W32,MB32,np.float64,np.float64),
 'C f64 win/bank, f64 fft, f64 mat (pure f64)'     : pipe(W64,MB64,np.float64,np.float64),
 'D f32 win/bank, f64 fft, f32 mat'                : pipe(W32,MB32,np.float64,np.float32),
}
for k,v in variants.items():
    d=np.abs(v-exp); i=np.unravel_index(np.argmax(d),d.shape)
    print('%-50s max=%.4e@%s mean=%.4e <1e-4:%.4f <1e-5:%.4f'%(k,d.max(),i,d.mean(),(d<1e-4).mean(),(d<1e-5).mean()))
# cross-variant spread: how much does precision choice itself move the answer?
B,C=variants['B f32 win/bank, f64 fft, f64 mat'],variants['C f64 win/bank, f64 fft, f64 mat (pure f64)']
print('\nB vs C (f32 vs f64 window/bank values only): max=%.4e'%np.abs(B-C).max())
A=variants['A f32 win/bank, f32 fft, f32 mat (literal torch)']
print('A vs B (f32 vs f64 fft):                      max=%.4e'%np.abs(A-B).max())
