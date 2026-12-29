// Input acquisition and style-read timing. The stylesheet owns the classifier.
const pad = document.querySelector('#pad');
const ink = pad.getContext('2d', {willReadFrequently: true});
const network = document.querySelector('.network');
const side = Math.sqrt(document.querySelector('.example').dataset.pixels.length / 2);
const normalized = document.createElement('canvas');
normalized.width = normalized.height = side * 2;
const raster = normalized.getContext('2d', {willReadFrequently: true});
function writePixels(values) {
  values.forEach((v, i) => network.style.setProperty('--x' + i, v));
  const start = performance.now();
  const result = getComputedStyle(network).getPropertyValue('--winner');
  document.querySelector('.status').textContent = /^\d$/.test(result.trim()) ? 'Active' : 'Unavailable';
  document.querySelector('#lat').textContent = (performance.now() - start).toFixed(1) + ' ms';
}
function clearPad() { ink.clearRect(0, 0, pad.width, pad.height); }
function normalize() {
  const size = pad.width;
  const data = ink.getImageData(0, 0, size, size).data;
  let left=size, top=size, right=0, bottom=0, mass=0, mx=0, my=0;
  for (let y=0; y<size; y++) for (let x=0; x<size; x++) {
    const alpha = data[4*(size*y+x)+3];
    if (!alpha) continue;
    left=Math.min(left,x); top=Math.min(top,y); right=Math.max(right,x); bottom=Math.max(bottom,y);
    mass+=alpha; mx+=alpha*(x+.5); my+=alpha*(y+.5);
  }
  raster.clearRect(0,0,28,28);
  if (mass) {
    const scale=20/Math.max(right-left+1,bottom-top+1);
    raster.drawImage(pad,14-scale*mx/mass,14-scale*my/mass,size*scale,size*scale);
  }
  const alpha=raster.getImageData(0,0,28,28).data;
  writePixels(Array.from({length:side*side},(_,i)=>{
    const k=4*(2*(i%side)+56*Math.floor(i/side))+3;
    return (alpha[k]+alpha[k+4]+alpha[k+112]+alpha[k+116])/1020;
  }));
}
function point(e) {
  const box=pad.getBoundingClientRect();
  return [(e.clientX-box.left)*pad.width/box.width,(e.clientY-box.top)*pad.height/box.height];
}
let last=null, pending=false;
function schedule() {
  if (!pending) requestAnimationFrame(()=>{pending=false;normalize();});
  pending=true;
}
pad.onpointerdown=e=>{
  pad.setPointerCapture(e.pointerId); last=point(e);
  ink.fillStyle=ink.strokeStyle='#f6f4ec'; ink.lineWidth=19; ink.lineCap='round';
  ink.beginPath(); ink.arc(...last,9.5,0,2*Math.PI); ink.fill(); schedule();
};
pad.onpointermove=e=>{
  if (!last || !pad.hasPointerCapture(e.pointerId)) return;
  const next=point(e); ink.beginPath(); ink.moveTo(...last); ink.lineTo(...next); ink.stroke();
  last=next; schedule();
};
pad.onlostpointercapture=()=>{last=null;};
document.querySelector('#clear').onclick=()=>{clearPad();normalize();};
for (const button of document.querySelectorAll('.example')) button.onclick=()=>{
  clearPad();
  const values=button.dataset.pixels.match(/../g).map(v=>parseInt(v,16)/255);
  values.forEach((v,i)=>{
    ink.fillStyle='rgba(246,244,236,'+v+')';
    ink.fillRect(i%side*pad.width/side,Math.floor(i/side)*pad.height/side,pad.width/side,pad.height/side);
  });
  writePixels(values);
};
document.querySelector('.example').click();
