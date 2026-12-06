#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;

namespace {
using u128 = unsigned __int128;
constexpr int LEVELS = 4;
constexpr int MACHINES = 10;
constexpr int UPGRADE_ACTIONS = LEVELS * MACHINES;
constexpr int ACTION_COUNT = UPGRADE_ACTIONS + 1;
constexpr int NOOP = UPGRADE_ACTIONS;
constexpr int FEATURE_COUNT = 4;
constexpr int OBS_SIZE = LEVELS * MACHINES * FEATURE_COUNT + 4;
constexpr int CHANNELS = 64;
constexpr int BLOCKS = 2;
constexpr int TENSOR_COUNT = 8;
constexpr int SAMPLES = 64;
constexpr double TEMP = 1.0;

const string alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789!#$%&()*+,./:;<=>?@[]^_`{|}~\"";
const string packed_data =
    "&t9EL5+GlBlBXLFA|;|RA8UnD!Al=f8dpx5f?P]u/v!gQ*_\"_cvl<Ga#9tZuYD+Dne=xm<Mrd{g6[^uuOU3zB0^4Q&v#pt3w8Wavr90GyHS3yN~wisRMEG1!"
    "`t~kuc~*Rc#zDlvsE{gJCUe5d[QM$e6tB#I%QDdjsap%`XPfgj/OPlaZZ@]f00r79P36<8P,rb3RUSDWINa80bZwHGR2gbq8OEaRq*y+Oai38CY>pjGO%*;n"
    ".mLd*c<z{+6RYprvYbv:D1bjQ`75Cd9sPV/D+:O8BNCp$qq]ahv_YT7u@d)OSi3aW8Jr{Hz4_{>1,g1a5en8]YH3roYM1g3:9[eDAIS!k\"Ua]fH{/MOY:p\"K"
    "dJ:c<w:)<I8@^OOSyyg>%Pbp97uXBE1cWJf;>v.a3U5|kaBe3,G[z=mBH8BeKtWjjJs;7!=`A8]k[OWdG}`PFdKenO:OMr9X\"/@yg89,<o8j?wWfYVIu*D(i"
    "p6mZU?+sIM=CfkL*Ed@k*6LXO&UC|h#X|6paYP$Zk%M:y!{$h<[IcEOa%gTd?fS6C39dNIg[r),:xw?JP?q0_wgU;1e8^mOeNJ[TITp^8A?D3cdUhz[TUY$4"
    "WVwXYpSo\"ddz=|{kZ*1Dei4%POg`1@95OaQL%e[<P0F(v,Y0^Wn,2a\"bm87bs*JO`\"a<PsGzZlKf{@9MfvQ{Y8@jo?zCuGx0^zYSulbwnO2U5KmM,K,BP7RM"
    "o7}{CrsuZ#|BC5`B!]4c|a1vLr0dQ2^>]GT1OMQe`#Y{h{Es_OEUp3oTh)E;*7eMo^a@R}!zivNzXHhRF8:Z\"%?p?AK2pHgt(z7r/Is,Nd0+3xK3,dR88GDi"
    "6Q?Lve121;ktYH:]Kf@n}u?<f0T3<P9.#L@R?xZ8uI2tIbyDfgyj9|e&;#5OyVhI2cs!,d:R.a#Jbp9NVaC|H2fVSpDPiKsTFyh]_/}rh%CJ;gs+DX$#y.Sa"
    "EYEPGC!N79P,o.776}GKs7{7Dez[=k#8[X0KYibW~@)iJH43hN`q3|[Oaeo/#[b`&B(4gP7Sv0\"O}0%x/`Ew0xrwNcouh(0zr0PQ1c)HZW_OEF&$V|~hR%cZ"
    ".c8(7do|g6FKKVH]R.X,%H|9|,ff]Pl,]Zd)WR3u6*|8hfH>~jttEzs#P3kDd*(wecH>~Le7d5COoESR~:MrMc9tcM~[Yw^+5eN#j9dvvY:5sFa=_8Cd5zm4"
    "2k5kG~W8Laipoevl$u_7}mZE932RxedzDdJRP.q+qa{&P%X,I;lMxJ{=tO1wSH89_c2=qq#Z7gfjiYyzwjIP6Tze;=H`,H+4Lv.H)LDD:e>f=f(8NpU4gmSl"
    "V&TX8H:4lL{94&b8)Y64+)m@3S&M+Wt<u0W].EP!((CG*gv+=c]N:w]5H{sPvWh0\"@R`?coz)u5)M{yC`W?0t#lXT*G6Zg]1(**wYd1462=lC66k+Y_LAews"
    "8#N8]4GSB^`1R:;5%;z^,SkD8Z9t8HmeijOQ/mruC4_t8H3mtrZBMp!Dke*k~T}HE@]8)CD:ekOJ0:l0^f\"%0+v8>gHB>8MyjpG1oL%Ayp,#l+nZeMKoDdYH"
    ":J>O&5nm/!m)YwX3xM9@I]eZ#9,pS<`u@PFkr67Xfa;cSThDx8ptCxAd2s=,=*kHV!ck36`?H:!,`5SA6g{hoM#4agTSE#V5Yec9jL+9[(>w{Z/pdPfvoHiQ"
    ".X![nZm2Q0i7o_)Q!#Il\"fV>RjRT?STOvBB<52OMSxv#5F[c*=SPeiJ&G8*F$@I9\"im~7:eU3;X39bSJZK|Ozds=8]n9hp!ORa0nOU9Djzkx4gaO|d6D0Xr4"
    "d|TTp*<HDXsf2veXlz=weeBc|Wi]nboY`|H!iMl7bO?6E]5q{/ow`HpEW?qD=bl&aQ5BX*\"Mfk=8|qY,{HO7O0!`EUkagh2K!<%:20?O8LzGdk]A[74Zu0ci"
    "Iy<o.O7Mvac)d)j:S7(RK7MUw]mge!]wT^%dhP<E1kD4!?a0*xLb((Y{Daca)o6Yg].54Q@Hn>Uv8!D0I5ie6OTf8D[amc3x7I2*>D7j8H;\"BszlFb:vuM)D"
    "/omPSLI#B;0UNc&0+\"8ySaz0G5YQl<e[T,y0r!(Hu*\"$@+QdpdVn#(L0/7uRQ79qeo4:Jnk}V=HN^7Ob%L\"A){4:K4oi%0}q3U;yavb?!SNN#vZh3y@+per0"
    "<6)Qu/6wPM[:x&NdGddwSlMc,L/7e2g{_NSU&xL=uzJ0(&S)cL6q~+NZr@&V}0XeeO;Be1DfMr1c1580:ufm:+{fI$Rj5D%B4Pp?M$h^Pd9yI46u.3N{i,=X"
    "{P`c2I^`33^XMHmNToaGp#U0k=JbjP*f+uo;`HbY>8bFOFZKE8Nec1q4iZRUKloYF8E:YH~uqObZK=s,UJ4H)p.UiZk!<l^b[s?%Dd`d`8Wa3GmM;<,Hq6cc"
    "Q#(Zc*Zh:)5T1z_W/M:g,+kf4%B1B6OOh8F?Za)d25B4+dB@S7&MStpm>I2aekJJwPz/>O>c6)rl,:H0BPNforMHlX70%s8Gf#b*5Z,ae9\"wv4=5v8Xs<r$4"
    "[t|0&yv1y{yVCP9a!q&olQG@[MtNqF/$0%tz~8#,xJ)=VD*b6vWk%5^#}I;W+/XpL,x/>lyyb!WK=[SfOt5bq|MYn85Nv6hfj]rG17:GO*n0TEcfT5YeCW{5"
    "@8&JMb5da%2:Vx6glQw7}OxcF+2U6U2YkMEXcHfke2%ck!:.~ksHZ]LZu2}{,RQ#h7[eW9z`}c1/K61tnndwGxMfl?p=!K!HD8\"lu%}{3%nyh1}!,UD;d*4e"
    "=gLd.:c@r6nLqJcKxUgy_3]SVAK[RNlPBH=QGM7UAI/0Wu.eu^s]yc.J@GbJj@C6.WB@O,6Gi:=izxel*ZnCLfm[#57%EN.P_N.j0&fa3a6v>\"YufvT{E8]W"
    "/E93#?nzF!$+9Yu&w,5fAoVHb0KY>M&QTmd!0D;d!z(9sb%qo73a*j?[${9?!8gMcLW/J}A/\"z%h4X*gEPoW?,P~s4)u/9*f7\"{6eRP7acuelsX,H;}7<SLa"
    "p+|t/G^4ww$Ms@6lPg;fa.],h#~L.+@cg*vzx.E)G!G:$E!D$Wz.$2*dX*!O_X#\"@fkH~Z?f?/FHSmN0{P(_|zKN5U8.M5$8+:,_OE5cG.ECH3XH&4hiEj69"
    "ai1HJ!h#?JE;LPgWz+XOm;/#=3}Y{9:6qR#d(5$sfv++V[+bo`{~l9LvgP1KsjyoT`5dV9O@?ie!3+Ed#OBjTmiS~6fR}73J2zs:MzNZY[AlivxaE$k#Ap7@"
    "UO7HfGPh4?d0KwgG_N(g)wzdp)guf/z0W6R|Q0.mAPwG20<MK[64Y]/a&tRLW$S0J72c1_QB3?F:w4/`~kh*,7cfLLOE[580^6Qa|].t:f!GrjV%J!]1?ZnY"
    "wL#%L!+:26CN/E_i$f2/Mz?BmN==1a%ctqGUrxN00Oil4X%!pG6:j!Ttg?UD@DJXmY:gzG`di5ubJw@>Q5weYwX`30^uIa2cc11f+dG6G8:BxIu09?RHn4`#"
    "Z[+81lgX4jR7e&nS57;ccrmfrXG0;vzvY,%Ec8]Lz3/(M^`d,NYqax9[FPBepr)+z(~dkaDe[5uM=Yjdy8UP9MiY~t0Fl5$O<b~Wk]^c6);1?F9XP5xiSt\"D"
    "qlkyFv&0~utHEx~Z:#]I\"0GpLQ/e5o9:8!%.>y/`6B:ZO[_ZL4|/IK.de8Ragn4DmG8Fyr{sH|4@6XuTyt=#_^MYWO.nP{Y{F}dc!#TvCm0x!+9V9>=?:y[S"
    "~MlQ)v>O@!HHc3wQ*=!#R7Fbn3(F/^##]MBU,:YLR,FE%!oQDW>=<ZQfCY[Lk@OpxNPK(iB4:w~/R56)E^9x]Dmc\"zQe.}AvU7XF368:EMq0ch~n:[;n&OGf"
    "k$M,KkK{MQSHj6i}P2(E@xu+gM]IBxFX0NFn6uJSjy2pn\"APAe@7sap8AGQY(#*QBLpkTid2!by3)I>`(#s7Ad77tXy~xdH5li<L:z2]oEe!JvUwi<pvjcya"
    "wOIkmj)OrYwPj4|7GeS#)<Z7&1ia0UP6vxQ5j{{Q<j|]5wJ}(HAy>_)gom;Onad(@G3=VeJ7ziiBJgw%9zBzGama{P{w6ea,{c6.2Bu8I<cQCLmJ>:|r_I/k"
    "mtvP]Z]*sa$it{fN.b7+d3!%#bW#OS[<w/oCqc2y~L0gb!NPv\"U+Z%0|JlbXg,\"t%W5Y]7*ZA;UC[A8N\"eZcZTQ$t@|N?)DDp5rG`/35/5Ov\"y?O!c^@+Bu+"
    "4`[4l`7fp^\"qf:28Fd:hPiJZzb79CYl@::\"2BfE(ZD]t+0<wh9:uk4IO}Vi\"wH3Wclo:p4RFtL|8@++TkxD1G!$X]LRZZkN_G5WHT0:W]~;Be]]Uy+LFUaaY"
    "AOoh{N5{@fjGaoL1.kA%gxhR,HSghQN{j6VUWZ_vf2=:C2N(w8uV.D%cyH4GuLfY5PIi?u~2S2A;?yTtblXf1wbgm;>k=Y=#&M`b^G)5[4Y0NqO>v8uH;+yg"
    "^/zl6.k@iO2i5I;,2%{0trI.%(gm^43Z>vF|_$7@7M+>^?_vD}/di!W}}_{W[N$X:)Q2w~xue9!cZMpTVMd:z1I:2qnmeODflyt,P5$Bk6if>pCYJdv;tt^Z"
    ")QJzVPvcya{En9*B/5_MsnW:V,Ee;l\"}Z[8E1,7Yr1qVPfkp;9KY3S+s<fI1{zfx.,l<![JY%2echvgj.7Lb.Pqgp){0A0{6HXy/lvKbwv/jBD]@tP~{G+#["
    "(U:,)8mgpR7@>DWbz0hL;3H*UQ$]:y:$<\"v+KYT)y4wl`B=6vNPK{ctlDGR3UkaBjE!]kd%6~L5UopEN[XlwL%GM_0+Xg:Zecf\"DoZ{nfxw]odH4Tl!16KFo"
    "}cm0ww2N++x]^dqm(1c)>MuO(Zex52@1>HXnF1;LL%bD,Ifb[T2_.S)KGX5E1vCuQd99S<`=Z<9M7eBv>s78XepMWVV)5QKD4dp#1#PS+g{kCU11fps#5dB3"
    "gaSJ.=F5}0l5HpOyAey,6ZJFpT\"oU6AK>S[k8K{7.GV$h~]G_(;Z=cn<Im{t*@2N!YS~R1;\"P+yUm5Fn[5Q@/N;J{Nm#%DgeC6$<#]OihOSOBQxzR<6dp69b"
    "wLAFF,aeA%ltc`d*Ex6d7y,>+R4Y)7;igH}(&wqdv57(:uH;wOhb%HjNTTe@40BV\"Jm5lXaeB6]WWNU%[v+b]0,%2=FNc7;jhE]>&$+EI6Tz?C)+GPFf.>5g"
    "4_&:O6dIJg_`4ZQbn5Z%|X%|D,`Ww3ZDf&e@oOwT^!]&y%V;.6?n.HoOo,gc1`U&Q,Jp(5siryozgziH!8]>V9~k]Bacl&\"$}HZ0?OiX0?YWArr;w3A}+\"7b"
    "!#lQSH03SIP}3dGlo0ZBk^s,vczMi}=Fs@S8]cOVe;:Rbdm1WmlwQ.[O.ZU&~DST:RQ2,jhIq$bJ4zp3M4W9R%n8rc2%7*.39SFO^C.ngY~Omdn7j1Vd?uc,"
    "Sa`nj9J3Q{QMMt\"*J$$w?HB!?D_^Q.c,de(^Hmql7j6Pe;WC4/F:5G*w^?ymhYL8bh[czFvs00Y8y~Uo{c}7d;witP`wViCNJe#IpT[mi*885P%8c)}7fHVc"
    "S8F|Bsc]TdS*&.hcAS*MOP\"5=HHMM0r9N;XUj!pl,i6*u)RmDeiKAPuFsHf)BtW2!4Vdgt47cYSjGk^m6u5HHM&hs\"(Z%BjOYr*v[$s0@4I)JJx>!?A0smDd"
    "v]C!wl.NNezl\"h#HkP_t\"p>,N:?d;1*x=`NbCP3X\"E@{[a_5\"E:g`sKt$RUHv7D`Y3qHo]6b`#CYWaI;p7zPpgj42Upd]#!&G62&2OneDf<ifj?c6PoaoX4w"
    "o)J:W57fR~[}Uapc?fu)Va!S1w.TFktaQd]/P2dp%Zi3FPnf`cIu16$M!6bJGFi4kG<dr5wOR8J6Za}bg1SIS54:wOKdOV<U~A/b&9K}]2_8(Z,eYqO<o|K{"
    "fR}Q4DpGXo2e.9i}`qyVkl~fSiKgO}{B|O^T<LKtA,xFu%X?!y@8J,mX\"x<q&w10S7NNp.)fboq;W67,l$B;:6wSg:4!g28#VOtRBUWpM}ZcJyU6L>@u.]7e"
    "~tP~FR<#+K(L2JF<XGZ;:xpHM;;n+wudc2^KbOZ*H9@O<Pr=k?uev6r|jj{[r7mdp6e0HwOY57&b%<Mam)0HH#C)kzFls+6a$7kaaOR#p7&Lb+69M}}H;5]K"
    "YE$Lowse|tLl_a@:v4:l*k2/W59dYv>)f&1@}kBfE2_KXh~o*NgcmdR.>wce&9I$ML]dVD#U\"H%;lEzG^7AY[$TV)fje)7W4K%RD~kWevy<i06SN47Y:u:!k"
    "D}!;/5DLs7oq:OEZ<a2<x#>:18JfZUE*Haw;0!VP7r|W`O$d_e&@Q^Q{,5?iqpjyMXFd]84>Ke\"[bDKV,#[r+!l{vM/k9<|8(Uf0?5?XonIb67$bAvNnXa$0"
    "oN%L>/tO3zxG730a<LBGPwVZRU\"g(K+jrN#|I_0?h`2H/u?p~%i!fDeSCCkvl9*u1MCUHi4p6?QFH$ZzfMH38l]cT:IeqxI;&5jWj6?h=!ozF5murus0|kPS"
    "^y:Q|^UHPN[R^CO.zDhH91Tv43mfLxRa0p9?2iZY+8&iD\"3H0jvuSd3c&g\"0^:kQbGp88KOrDGuy2:RJtt4lKg~nB(gj:j\"6sKf:vO/thHkXPr_Tf^oZ*c1t"
    "C}3ntH{8PgC*`J[74D45NJj{@I(OIfs3tXCWSp\"5,ea%4@0Uxc2cU.?Sjm9+KYy=c,;!&dO7:WQ;Oh8%u:r&SO/_\"kLaif<7UC>$8jsLnY@Do_&t[C]wltc7"
    "e!i,SbYPgWT||u\"7=d&`hL\"tW0E%^Z^2`(qa7c,<:o):8B&6BYZsg[]f$d#!=%%2vV~l_gYZcy~,20(5+hU#sulJgdC4FHj{k&s,]UyM`3CW|#z2dQBU?%A}"
    "R/Q#*%\"I=(La#ck!oOy~LpuNx$m:*5O)X;M40SXHu0hl6Xy3?>X,*u:OVKm/D4,RoeCpg2C{J.}w^W~6lnmE5d*PwewDO,[7e/&4O8!&S?Y7CfnC_6a>&@kP"
    "Ru2FD#4USeD5Qq{:XfkOYeqx].}J@#sO%O^q(li2!F}h_QfSs0|v?bdog!nEKN(OEk4zbQ,DhG7#Y6h~(gq,YcCMRoU\"PrGzN!@yd}ota83b{&C1>rg*45Bd"
    "zOzC;AHlsa7#>sS^A@^7%l98m<Aul/CyZ*Nonm1]pX>{$upX%BvN6e`s<h?/FeQ#$q^D_d3O6d[KK$t;i{S9+hRIEFWJ4::6nzSD8_zO_aw:yKwlyB?8xqVc"
    "/Ne`p/b7o)+d.g26HR6EH%]tI6XP<Xa=il:<k:Bq#r?]d3j]HcK%GB@yTH6MsE2/GZS`Z/Qu*x5_V<37Fgwu)y_$r0=8dQk7&}Valzyn{&4014dD2b98FnUA"
    "S}2zA&,pPZ<=KwgU|fOUT^VGP8ZI<z)fPo&Da0_}l@A;BPLa4XcC.d=Mi0Rb6%V/dJ)/wrBhwvQi\"w4V;3Qm+!]utQWp,y1P4?V:d4M$Ezk<HPLgm<w>]$L6"
    ">M/n7+.gS)dHH5VZ)DNR6Y%XAQ><+}z*%O]n!5[&O2M:N0yE#&CGt]\"Lp5A+M!Xj|L}Z03\"wE8X;(0[B}3(ST5Xa5g6.k)Up`PjC5oq\"=n&Z#cHE64cC:d7O"
    "3d,e$Rv]$e3%_0(AWOW@CPnVuZ*yY%R;>9p~(DU?OPGdUZi4NMT6!LTi8vBeF5]dnt|;}n7|S,DTmWc:k@QpGNjer!vOpz*H/r7bLLVi.7pY1T6QSH$ST4sq"
    "ne(4G:\"H.6Z%(TuS?ZeW$h<])KCe_O^ZIrTC~|bE/v}I%N4cg]aZ%9N#J[2#QL.TML&~mG6H%3&WFQg<GwzZ21uUGK}!KF[MMX#e9%c0*y9xx<&4#D(Y6ZV#"
    "DpKeoOlOYH?b}/(HV1D`]{LN3*4i!!1nJRpH!Ns?xF/+wDa:!3sYkjl*s+nUJ5M6x#LNX7@Wdgt,\"O#HS#%(X\"gJWN48/rMf~d6D1dmtDLlN`8/7Dd9CQeQa"
    "7S@8+NdcP_qXaHK5Y:Wa7c!wcb)5ztfv?)RO5[GK69a2Xy5$CUPf}kFwjdklg{2B0H;9igf:[VKoo0;w&qJ0ptGa1ftb2ECDa6!K)g$;lSd%IeVvV|,_V?N]"
    "GY1@{k,[pi583h=wf!T5X;Wh;z9Is@$v<dNz_Sk23B^99FZ}R7^tG1)1UE9o(S`OneI}),QfIpn8=k`Q#kaX>cGrvt{nU^g],O4QDVol1BlN`hzG8q9D1:1y"
    "WSS~9qtwuf9*tH1ng6b69O}P)~c5Y:Q!b1BsQ?3wZd._8H<YU*9OHj4;3J0]*0,!fbTN3//OCdzT3pLrZ6^6xU(eMBlX1;~58Yp_lAGHMOi\"^[6OujylPShu"
    "<&>Mq0IR9J.D/g8wAd91OaJ0~dbamXO74+*do5ZNSnovN6V5G0@uoG.YYp%j`avj8CTA#%hc|5>m+:`}.+}S3!+M<y,BC6WfA^2/=O#:e$?n[8w&@OSdo1;1"
    ",3`d;5zo}T]`5GE:S9[XLOzZpwtd1*N?d`,SyPqb65|p&UXd:4#=BWm*ZDCZO)X/c>VdvMSX%}+z{7Md*4Lx*wd!h8^Ru.AGbhY?35,h,2`?Ya2z;7C&.|K{"
    "8DCcw!&YW,95eOAjxk}{,fuGpy1P]pIUDawc`C2hXt8?EOaZq9wOwzvdB6{Mg#qmww)eW)7a/Di*X3xhwfQ_lDQc;d\"c5_?Wp]qU/?z*bcZ0KOut)TUJklDd"
    "L5f1PC0&nagf9g@ebO7#779cc7M0/7#y[4%Z,qcR~7\"V54:oi2~:N6tczGEmTaQG0z(F^2`d8wqdUlBAOOy|eF]8Fhn|f*.O[Y=9+MApHN6P/c/@ZDvz!G]y"
    "5F|0ltL7{Zq;0q&rl@!Nz`9d.^WMUI?oWE||7qCa1cENW8M}]GN7Cd`cd[E5bH!24K0^{[cw|TegprO^tS$HRUG[fR#t*dO4]GCpmVm]|c)kYON<:o\"N&r%9"
    "K$E8V,L(9T:h.+Ma;aK|]tQFljD45g8j:H{\"}7VXvpV#4ndYH4dZ21JzD:wem$O2Cp)SeO4Z<6HpTfY{|LIV@L`?v<N/;0@gk^Pb\"Z}a|,_S`^aHN5<UaNAr"
    "%%`d<ZNR,61x/v4g~4zN#W[S?8=_OeHT||<d`5kQk\"%83HG8jVAr7QcaDddw,NQ?/g#ZVdyx)S6%XNwN=dLm%esz8dZ$[Dd4#4u7Od}0N87U=?R4!K:Vvh{c"
    "*dg#6SDGu0*N@T}wectLOY21F0!{o^7%r.s#o4z$nt?wycC*B.26*uGNGj{po~5w40s4c6v#,S;7Pc,M+EZ7V@^O,S^WO_(Du//6GkbuY{Yw2Y*b9vY0zjM9"
    "!eULpmOdd;ksLVTDs/U,Ab>r;S[mE#@5<j3CD*y%ae[$5D<L\"[96ucsJrN/!IYFQkbW`XphivFM3d(jz{(JZ|eAx>kcCv00OmTwbrtm2@zn6D3%ZVpZPbeT="
    "b9b0Z@21*X9M4{\"/CI[rYoijt0,ZZe3H[bTT#dM5`c!NNhy]\"H_1/V@#gOvl7eh^ArQ<9o1LDWGh/zyl`GGnNtn6.=:ZKc5yFPO<lpv7ZRRU28/Lm:P$4GC~"
    "tV6Ao6*`b3W(=w</5x%DSW8gs]QU<0,J#?\"oFO\"Yl8il8tR1=9c}fvxVeP?Z^T$+hv4@HQdZZ__Pk2xd40Qg.3MUM8;a.;;d;[<@O8m~2mEAxH+]TdPe*34b"
    "r@GQnrqJ)]HR*H@3]M0Q.g@ZjQ}V?xBk}oHOxW/Q,g:i[cu$nBd})4q7Id=yA2Pt>`)6;i5kP>G,Q0y$Gmmai!{w@Z5gN|HF#@1Pphd)$[s]szr3[t3X6@)Z"
    "8cpV!kF(Yu\"yJ_jPuhBu9HYmL[wM(gr7XaA!XJM!:d(Ij}HzdkQM0d92xV<7P.jYIQrp@WtZp**JAYR)El*?@aq66Y6h%4#[%Wo7vBa`X{rO&U*Ea)4%|Hlj"
    "R3FAD(k:0Qh>%VF*nXcyDy|`S2Bl0+YgQLFf!I=#]8>U32nz]<Qy745vm=dfY]7ac>^d\"@~BR5Vdcri4I)X;x8acEDW{CDyZPX^lq;xBSN^jL>F##D+dW%(F"
    "zmYba]_Z54`,1=1Hz7[e#]jsBd}:!tnh36=(P7%d{txj9W)jhPMd=IFS*w&:S9gizTb^]kJdcz@GS<NN%8oiXqEZLlU0>0{G$fk^Pw\"U$dOE0=7j95)e/N8K"
    "<!F:j4BJ`Qv0qwlgr*%rc7y08N4+R~9EEooG3tKMh/5/Ga5c+ODFk2GN0NWj5Up$@ceG36=vj2^dI,@X;Vd#p;lH;8=dkvZ(E:7e/p2@:Ow@0Dtf(*pr8W^S"
    ")KvZID<$:!1GU8YId*Tb{j:Y;fGcY7g5b6=j1$;N@<=zu4Tp)(f!V]7X:Cnp;rU#T8>,Fx~DvGc;C6jVCJZHDPyXP4~T{0H;]7=H4fZw&U@:BvGy&Zs^rNqe"
    "$.SdzNKHQ6)aJ@ly{O!c6r3z_^`89Z^Z(Hh7w~;#GQ;dPCXvTa.0`zR7MI]I@DcX(2Ocw]X0}6kaw?)SnD>:J6vhPSdDr*[fg1)a:[~`zOMiVoB}\"c8F19Jt"
    "NItOH8:eg\"_3Pbk)@FB8LPUTz&!kmaz6fhOyZY)PTPAjls:7`0D4,[8}%|%[Tg*c+EQmJ*4KpLkHF<~\"*+\"eXr;1?yDYsNGN2R=UNJvI{yb/$Ml<^D3e1g*|"
    "{O[d@N;jVcZde`#dD7jJ2tU?I,1dK+]g~h[M,MocTWD4T`~d4z`;CzJNIZ=Z@?;*hv;@ON|V;OmZ7RA<Xt3xdYT?CaoZ^xY2iXcYk7EBAfj\"[[n+tb3fW0.r"
    "P6&7)KFwHGyl|:s45F#fA~cPBa+^,5coU{]7nOnW+#k]5;?u0}#fQ.GlnbbE{cYHn#U3fYhg4Db,Ez;47TR~vjIa(aQ1mstGm*p3.BnOSCs2*;hvjHd.o<[D"
    "Ub\"dN39Pi#RNVX1w&*S}9F?(CIy5n^LaLdX;>crLq*iPk^F50P3U>Hy90>\"BbmY[[XB8IWmq3@C82WobLt>!b0f49;pk:g%+jdEh712z7uD5Qa/oU`~c.d,x"
    "YiD+oq:BycyLXJg/gY|OaaHys_e2f/ex{!zK:g9]/YeA&F[uI:<d.yk:mHoY>7fb=XxjR5BCGI&T#C>BP,THvz.k^Q|r{wDeqm{)]m1`24B\"ZZJz7w):g8\"o"
    "z2B]wwAeo?CNKYU{u8@i@;qAZ<,Okfur)ar;w@nQ}gK`1P+wN1&%Kc9C~[t7>Jb)O8Y>*55PP\"/TlgFld,/c;)_C]^v@DQte%c]V_Ohe)7h1U(HGfDIV@(aY"
    "f7<Mp3oJ0HcQ#DZF}7gQf&u|Ba^b)x^*,dYjA8GRR)I5oXnHb7B7Wq3&Q,9W|/X>E([537qEPeQ.}|A1`7h[_NkYb,IdH,OM,kt#/MjH9ko~7wRDq$)U0zWR"
    "!k{e1g.GlQ7S~M)ZM#cKDJM;84uAgu3nqYaOvX!dyI#UX;mz%N=.e3i,jd;QIesl_u`O!Ly*.58?a;TwZnD2(P57cP|k>cT^|uEO|Lh.[1WaReYw1;/_{8L7"
    "qcA>0:K!BNy6Yo6ZY2cJ00}4_m/EDs{O_WIGg!`AAPbew#Bt!v`WNa1f&ng{}07HR7?W$X<=ZaM;x7{]_w`16*nZ9$S$#8b*29Xb:=GML5qb=$<}D(s^/+Ia"
    "a{awBP@XqOpWdg\"@Ed)zBt5~&+5qs](aG08PUTT6L7ZUg3gLk2X;hk?HmX?uovBdT0?5FKg*!M^ZAzt7&D4.<2UU;1P{|+VX\".XZT$>MvPuk{dyjy!od3%R`"
    "ei6cbwMc#;s:R^e0g6DMvOX8tRhHg7(l>l$T(]hcr!b`S>lHWO^PFA3a*Za]wYGxmEm@>B]JddAvG#2?@/u6sWEzWi(ZgcptM6gQr`MPWj6~t,i)#y&v33V$"
    "ycHx*a56+)Cp3uOPbDLGARaMxcqu=?=.C;#w[aT<x^qzvu58PaL&rt{ZI0s42c(GxV#vxhvRG/#1w@:NcKj2LgM,=GA5mwM*%xfP1eDV|JbJ^M[L)IaR&Lba"
    "z;w6`D<VhYDDRe`r<C\"HqBO6;Yb!jFL,2e;({u[MDzV+(bVon%*K7@{OvVWZWp~|K:z7N`jzh3QldcEZ:ws4SYl56RJ)[vnl:a)04G},7L#kcac}[44UjjYN"
    "__Fx:$B5gz%5{u}|Rfe+lc,GOUMf}BZQbb;ODF6tJ1@3E.ZRD]g]3fIjLd:,=d$6$#&Ss6D5EG20vPu`cK7l;XI8q4OY.dr2pQJ}3/Ka%z15[NOV2&Q8Vi3#"
    "SIbO4BzM1i]B}WG8~/&8y:jGF]<DDd0zuEk2::N9nmeFkF0UX;$pEE$J+S:D*e|ylnGKu#>O!QS%6@,RGe;q#x8.ED=koVP1(9=ymH[7ZQ8XiFWzb/A(n#}0"
    "XbbwmPCg<6)wv:*8)S0^VcUU4w:pAI@P}W#w!d\"!KAZE6z)cP6DFE(G6D,KUt/^N`AxzA;rwx`CJw&Oa1Y[JXJ?m2Bc33EID)ld5:G0yv|&(\"}[v9E`Ph(T^"
    ")@t6`Rz6@I5iRHe0.eF=9@ekVec1tn0sD;gMpY[YKN]c,/e1;j+NJ]CO8f~WQ{06Op@6]kAHYpT`vdU!NlLup7Il@e$zOci/pBD7|@jr$LUMQGt0my(j\":gw"
    "Ca>Bbt,K&@]5MePCxI_f;c8oU0]Z#L$][clzW<j9sS%Q@apcxbzU?e_)aQ>`o/Ka4bY26`ah(d/LXi^]/tIriHZ2:6wPRYQl>dlHy}r4j*T7ad%Mrgfz)H?&"
    "sYktN%Qa|W=2p7AW~:PNzm*.ek[R%H&4[VLL}kvD2a2m<]b7KeZ94Ca18q1UPd^0ci9YutEw~Z\"Wh7iEtS=OwQE7&;k?QH*tV329;nTwmf]GaI9P2B38fb+R"
    "D]i]cH@!kAmZG3jY!N1JL!<U,tCz,#RX|KXp%w9Wzb?/=rP@B8EfKR*Sm%CdIvH19icwL8@Sd1;Fa0+BTPC^6mV{Q,&:r!Yk:%tc6]oe<0]4(R.A6DD3T=dl"
    "sA\"BqO;XUHYp`f.:G%F#3|2|H,!e:e!)t#ZY+Oxak?ky_t2H16KuIHHz4O_Yb4jaT5TH68NlDKH<^t.yd1;xFgjfXwTSIYlXEwkj=7Kag(%<$<c0{2r9Y%&#"
    "fD)fA8E]Bf+u47:kV},6]\"vlxd#e}G%pWj#6(Q;!K6`tdIo4Dbj+,doa7Zk*ca\"as)T82leB\"(MXB0LwsoNV1@I7Xen+g+|hRjg3*d_n42O2&:jxaOK%l^[+"
    "/XWvBDMYYYc5OP\"dU?Vl}d=5skt}x0N]Cfi@hDH[.@RN+Z:x49uG:.H4B3YEZ?)6^b#[W0{te0Z94Z.DR>QMTdtv(L{NEszw5W[2;d@\"e`qeb!Yw|nZ3E,*e"
    "xfoWTMRY)P2Y$(lGd)H//y|v6[~k>O5d9)IGcOX0VM?I:x4J^/x/5o~*jG+Z979XTfb*g/R6wJ<a~_il*/OeO)t[:e)#oaLfp^7NwS7#.8YU{JDSpltxRs>i"
    ";u>nNP5W>@Xh5uI6H8BY0n`P.D=:.2rL[/s0s]yV:6}2LF*BiP5]]ixO*IgejsV%@f)L:a6cG%0Cys8jC9HyhRiYgwFe.$?1NFf*@kjh~a|JcoV{OPzetolf"
    "\"|=0^3tr]5<u]O<Z48KwmX!@XPYjKNGM)<BGd(vJMrNzLZ:f..uc)KqHgMz@@.&l`O&z_z3FV$9qKkLe3fc6%8Bp^MO~NZ9:T}fd]1wwNIWp_WyaPk_6/R$@"
    "DPbM/gT.hoiz(0z/LI^8taudMt2UqEH#RN:Oc?28`c\"dM53FYn(S_k3U)!tfKRZGc6\"R8TcE|t0xe0:C<bz7LxXa%tYmj/FN{N;TWJZDY`#vq2zH&W/g]Zia"
    "~7yYQm(:+NND7O_Cl]E;gr~JT~aDowOcoI%TU$f#nMGXpkz`%!EE?y9XL!Wi<]@Xz1ZjVtMNz7@Wxwbqji^yn#:es4wH+[Mcl3=HPF0@:MAG+ZO_Vld0]$*J"
    "=YGs5wvh,~bCy+!uINhj!F%lG}#yB5XJ3\"`TZNF6tYWxQusli:q6hjY_x7~wEcfM/z@$&uF6TdHiOH[foe*4S0\"%JU&Z)ajl4{Xa=#v8[W+N=_&+dHc7#1bu"
    "|WyD`cN36I>M|_T9xiyp!X1l]b,vnRrr+WD8ufV)msFd5BIP0kzCNB}(fF\"$>&rL7S`wac2#WZ5BrHxOo@SKm~FPSFo2ia(W[BhaBVZT\"4K!\"dMN}W2t3j2U"
    "%;Y8}e\"R_dKEccD0?pt]K6c7^fV0/N]!c;^5n,|a>uAw)fP1JDp):5^OXbS=DfU2B;|xwG;>e<8D~a.o&.)K9oGNWd$?YWozQGQ9fJru$4NaTf8Y^NE{k:eP"
    "vKD>m<}t4y<1QY#CqtPaTgl}H~U$HB@3Ts[o)#H2Iz09/di/VD;[[dmP$!PTTi]P(C]5bK`|>0o3mc2t_Pm[#W#+3R^5`B#Nik$H0PW,zHo04W^({dZl;W.J"
    "SI%^iYU7KK@TBy>R(;FgcuI|F~V].cgQ%z*(gNZ7AN#GI~0z0dxz=/^^k^x]$W>D*#h28oD9p=BR{Pb,z0r2a$IR7x6Due<?#!T<~dgKGU7W)l^+{F\"8rR^D"
    "Ez[DYdZm|BMFzH8P(u!h5jnG%dn4y\"&@8PQ@#5CIQz)#vGv0q%|t!f)SLwOgikp(0g7uR5ok&h28y%N/I6%Z7>%+8l4e]9|u)K*MKP5BLy[u?<l;!!dDWNS."
    "8Omd?trd3BbYwPOc>F~dk)Da6&3Ff/cYSa~c+*B7kQ.uA9OUaJ$Rao#eo5fBeCM%>C@c=}si^TjHf7tExc3/Ta<0n1KOyp>B|jbfITvJQFb`(4TaKN0V@\"B+"
    ";g]G?[t4_:OPgP|>8:D590T6tR3_m<dDjflk8K7b(u;HUe)3)~*fqyX63J:Ba!s6tfcJA+*f\"XzP=jmRuh<!reQ7hVu1n<*O8dR08]Y0X6[MjC&tFaVM[z2w"
    "Y4w<F~Iv$ZGteU?h2Hs0vP$n08=\"`wla5xfZys/:QOjSmF.5EMZ:*2lXh8kA%HMMxh`U<7CBGHW!IO)TY?f8Uc\"1<ihq*Ma8bSvO{?Nr],/095YE5E@@\"VN["
    "Ye?^H64KjDrWIm]Zoz`9~tyDP?u7fck_b&VTY{sNe+/NKz`/=cFv>>Xq@Px8`dz%5(leAYgL?ZT{d!<w>/90Tz_^M6lDeU\"a~7&dojJ82c@Tx&]q6/oy)0,|"
    "8|c,gZA/H[xU%#&5wY*4[OUa}0z33`RJTbTDJc^B:.pxXYB7wN9gUP{OdG@(qU,6Ki#]!dL1g2iJa*dO,cUv4jJ`Gb>8!Y>laY1w4fJzP~A8Ujz7aO&9qtOM"
    "ad/3|,q>kt;7,UM7G~?f4uoPdFU|b:9|D:[4h5.3yOrC_dc.0vdv1uRKvmuV@7r?<HTc,tP]FNGO]XvI)&?<?dxP$g1Mshi`p0Qz<6{a`:c[Ha[}5j_Tq@5P"
    "LiIzXjiX.F9dTnSM]PKDcgJyXZRMJ6hPBq!V6}_f(0c#JZ_z:=1DcbwZv%6u7H4MX|\"SX(u]>0:5M6iG|WJPEbUmbNsLc0eQcjgr084D+zj!/t6Bk<M]$au2"
    "zNc7g0H97XGZL\"1cMa2c_+3x*d[SlO^g]teeLrEep4YWqht7/wfTx:hT[\"O2N0A3~Nm_bK:O:b$h+sG:~`]MX+N*|{*?K1u7*BbL++7D}WhSC.ahmuP8,o3q"
    "S.cJZy*y,babvtnwkeF7N#_$$#3OwY{9s,.fpGx1QAHM8{(G:N_Wjj{8Yoa1\"5a}x/ONBx*av9iQ&WmHK8NYtQawLdTH+3Q)/7#|d]>eX[9f@mwBaQ6T?u+5"
    "#UGH)9w4]2^[=7dXqk<qG:3SzO0o{5>_Y,bbR875nqZK%Z%f73RLq)CNK9?I|+k*e2id~5]CU=>nU]gbKt`?XHwBm5so/UUcAJ<0=8cwDNHl)[0T8W>c;RFN"
    "*23Zm`k<PX9d)jsEA?sHH,Ido~~oj@:SmEJlqpZ{9U#GTxJN:x5q,wQcCj+)36HH,O\"c,+C4DM4d98B|1t9L\"kxcgm1vG3td&7sd#6;nTa5HO2I$MIN%%+Wb"
    "/evZ!8dYCQ]Tzy9)?cF1J!kElA><HNCHCC3GNhjzPd}5jr`w6qO8Ad4m~7APRN!M_dEL38}Oo;Dx@{iWV/JmlV3~#>61nY/LpgSN1cWMyH(3H1xc3je]Wa3>"
    "uhq;T6415eWJ0iD:Md:$L9a%?k$DAePM(F<[T#vL/oU^Y2!i\"0bwy{As^BJa~d~?I+:!b65PEfcPfxGzl0?6FbW98q*7naW)Y7A?0@L6%N#:+^f?4ez0tND+"
    "P%SOuZr#=,.kuj53>PW53doi*:s8RV.,;8j,=Wq;_Sg&Ypr1$ccb%ML:\":~#fj6Ow@YD$fBzio:R1:O7cN6Be)}+eG!5=~j2>8LZocxhyYZ,pH=P!WVwq$D}"
    "|HFvsEicK.2wMY*t)S23OpK9ZiTyI^yX+Gu!?(tlqHk,1WU5zVnX9#b47TxI3{:Rp:07uQZ%F;7luccw64hQG6H8iEe/.6:w80S5pRv?u0kk,eFt9vO}4:^5"
    "7iV8Br|<8:g!A.~>.gOD)U^Q6AOH9<>d2z<!&mNbq+WYvj[b*w+5BI}k/sc:(iY;g6:>?Sj3w]YZ2!R;.3tHiPek]9:tcoe/j0Iuw?INF7kdx;H%0+w@uOeY"
    "1<br_<[d#40k!`<nil\"cdX@uPyZ*BQyS;mP76RgyFr)O6Rm^&+BNql4>36gYV7;O_7AY3%UIltB1[JO{ZDeaJyxYPF[uKNea)PRb)tNyPj2stI.+olYgFA!["
    "(lFMl;D6|HkT7qul>ZCt)yEDXpD80ZnKbQ?<K0)3:uphF6&DXR13np3IUYfO(f%I{c{t00z2)>pxLNhlBg4txzEDCNH8.E%g9q;t.GFv>Cj5JUq]QTjI)CQF"
    ">#gM|MGJdqZJ=.pu/1l\"\"&/SVOUZpMxV5%p/d593xcRb@w!ZM3uUd&3SC84aW[(]$<>cC7oe2ajf{D>c;!=sdoqHmQwOR<>h2U/0tvFfdYm<O6hbFap;.y!)"
    "I7X?EQg!~t~c~s6K3n`(K]Lh0%861nxuENLeNURV,\"qO1efV!E$PeHVN<Z>lRo(?$e233%O*Pi17Rb9od3!1iBENFTHSK+EM$0nu):\"xIG=kEcZ!Y2J}#jZ3"
    "lFAHnm=tPHbfr;f#i3B,nfSm4!AMx{L5:nzG\"33G6;,2]Gnau\"F*w3(Wq*`vca<:R90E!SL?v,RZ_uDFl2SN(P$\"}.0D]IPE@XF.8Cj2R6A9%a*w|{AuW;L5"
    "_G9}5cE8HTh#gm{$q@46BObu,<R5/wKzr#Z).I@6)aQygWQtHvF6l#>]+szGWc_2W)D@@kq,%g0{Z.|jruRMGYn+dEllN01qes7b)#4aedZ7|po;R6r6=ZhY"
    "So@f,H4za4=};Ixase<YaQCKaY6OI,IIb@MrB;,vYMPSYpLZYIv)zS]TXpUMPMDCSiWl50$zeOQfdR4D:Z`obV$Pd*1PwXtkTo1i.0Z8vPqhQb(D7U![YbGd"
    "fYjOtObavO#!xcfzm.((sA4jG5XmRpN\"1VrCUVIuSQcoX*aOyf7O<01%tH<siQd*O%3D\"fxu]o~)EvyK:CB)H<]!bd|7z=n:5/#v=f4eV|]^)SZOmK~gFtCP"
    "[Hl4[zYE@I(w7c67fpE3MN|6KPh$xV{+v1v3TzypfR9ZfZKFkC6?<SK4y}Y$>B#?wd<uGkvCy@WZMcjwFv7.cpe8.r4;4{s%,H&%xz26|d9](Y]#5jo#,Br0"
    "a8>m&YI}@0:s~,+K>[B8Hhk,ou.5Oeq8_E;OLbz?D0S$*#z+]P=wxXU<RT!INpk5NV][/^Vaf0s2[TOSo^EPRaHtgmmEc0\"O>?pVe[J}A;*5/3TW[B*wbf&X"
    "%(z=YY>7<QfW?B.<:0#xCmcb][HwzdeM9PsS*@cN/Ub:N>6ibe^00GKB+Sb]aaL)&goSX6i6rjdY^`Y`ZwZr,?^Qh*qaMac1*Xwzj{{7mPA((y*7}0#9fx3H"
    "v|iPveYa!0i2A;TN)Z1_,ZA,H0)6PTu*ClxwwWBd1n&pj#RQ*.q&saS`EIiyz#<I}I0wBfJ(}Gpx8@bPqSLS9|`c]Yk8\"mK%pt%kFf&R]w~O5j3L]c$HK65!"
    "RcR0iO]Z<nQl/I^83ZBPRMwNSlIDHsY56/q6b[y25/7DxZ&o~jNFgY67SSMfPB1%5z9iFpsb(#hD1df*kyr#~BE3zN?2b9<<?0P0HLF9{W9wpf:sG<+}vSTN"
    "#JAno~9%xF79mmo)pA%jpO#FYv%Yf5_GdvX3f&T{jP6c1L)iT^[BnJ4@O{&;ao%DE7{2<oe!QPVeQ>V_:^qd/8UmI(f!}L}:J!dp^W4je,1dCAy*Jn1Rgz64"
    "wuDG%#O8#ctYBL^m?MO8eN,W8XXM<cf8,ZS/cwbPEWz99vSMl@tP)L9./$Z/sHa8f*SwifL8wcQoY2k9QpWOWS3]9k*<*zssx|nHhf0w$dr:0S1B`SZ7rc3&"
    "4WzXUGb6@Yi/2&UD_VBY7V{a%jp7VikwCyL}A1m4`ZH)x&,CQhj5gubo;BcOQesL~jY5YGr4;[8I{y,lya<)?52UmpdOybQboGEP<c%eCW$#17(CLe6BZjZJ"
    "5@QKoR~gUPbotHv9Lv]p0xX+dYf.Qmhvf#a7bp<^XWazh;,c1%PPWp<Dodl_TVQyx@*NoZI?pt8f~dQ0phb>s0Na~cl:~Yv~L;0Nwke9:t>OgF!6&$O&PbR,"
    "EZczRL4uyYn8uk+%hSgXKG>!8kC2H~^CYe>1bV}7u{98;CS%GZkXaeAi1[~xf3nl`Tpu/bF!g{J9=WGdWw^f>0h2UktodVvDnaqia@QmouhOeGfanHy!(;n8"
    "A.0(H.Nl7Y/2tc=yg@@PvgrO,Zh,iH7!Qi!8q\"pj9NpMS5Gs$wrdh0KMzGyV>DPdW]FH`agYN7;@H#&*R5pG,#TBf8+=pD]R{,3R3=i{H9vYfyHA>(77)Zf+"
    "<aTMj{}4JJtMY/||HHQ!s+0\"xUU6TQ=C/k\"(B}+bi2W}S+)4UPOYCU4>^,U{S7HgiN+MBry:<$MMr!O.dluaLFp7i2bY5N\"Xgns6j2};r(p#md3/O,!cs)3R"
    "~a#Sb7tdwfw7%DYzCnj=ei~rxCNcT?xLSM6?q75M}f$L5GEH6dtrAMBRP[Oe>YDV{$:S*8&ge9\"qrX~:cs3z+aQbi7Zd)JTFLY@Xk3Sf[U]7^1Z;ysWUTTmA"
    "WB)OR[J/Ph<R/:P7vxwcj7uOzf0;\"QB{A;)Ndb:/x7~+w0B!Ft)$j*8BeZQ`V,/R=XpJjr=IXWY`V/B2Uw!&H%T7>Zf0,hGk^5kO/WGBKg=OY0.y2m?SO.8,"
    "7c.,KQ1gSYI6SdwfClG},;YygCAPX3=6Gf6&uk#I$B=LwY(qn~TlGzt2sa%5.nnkVOk+yY&8G;o6EW),wO1zyz7yQ&DTu0vOBeAuAGU^zSUK{H~47X}/)H,4"
    "s:.n!Za]ac=g0::}X{pNFdsrM6bX#G9fxDE2dR\"YVfy=|GV,WpqL.lB8VcuzuFG%1Dc}8q`Nach=u0fCB@?7L0V9R>?<3GLwC<\"u7SVxzcm&;N>M8B_1u|}I"
    "L$\"+4;0u.2\"Bb!RD}Zlm6gkQ>j=M}MkrS`T5f0d9l%e?/=R,id2Bjgb7kYdQvRYHoGN}>:`6u>i+I?,OPfXgDVac5dWOZiLSs\"LU@74c|=6@aVX*v3UU/E9|"
    ".<i;Cg{q/E;BRPxY_0_\"aKL`Ke1$y2p%s01w8fV)k]\"7eS9Ot/).rN%?AH8j`=TmLi{7VgO6Os5n,z:O8BRcZ{h22/14v#5B/P}7pa8z1PS<]BsL`em5*#Ar"
    "0/Rp5ls7Pbpk9ekm`|@MxjdQza~w/GpGq/k$@ik$nHvaEf:;_i^,zYLRcuX>&4^/a;)0fzU$[85D4a^xBD]mw*}Le)MgOu&!4cE6,D>lv1j[6fjy|xY0+:&K"
    "Eyrj89hG6G:6Dp;Lr\"H@pOEQ(u+5=|u0~0.!ZxiYc[;bQw9EIR%u]L}V9@3D[fG0F55n2Kr^D*cfs2hD,dV0LLiRGt~2w?M;f4qInd4Swl:f.DQB?}wYPKJj"
    "ZQJN0|0HrxpJ0z+Z?CZcDXsKQm!B^8~Vo|x`BdlHy0;hC5/Z]6BhZ)St<<RN)2:FUnKtD:z/^&)+FNCiGadeIz9,>M}RJ2iVON{vvf:e]3Y!_Tpt;6`O];S*"
    "k)O0*J<UTiCYo]>0V!g:6e]PI,kZNUJISmi{Q5WqzCx>jl|d((d|p;T3=7=f`YGEpxXjfNbX8Px7J}(,o!^Dce1jil6fmC`?mX]5~MhkP>%*l!n;f7ya^z8@"
    ".wKabl|Zw]^594;dVoUP}cBd/t0:l@i<3[2a*uw2lE(d!7$E#];6>![da3^t;>ZYzOld}*gG[,4uBJZ=3^$L)cZ;Y&.@/R)+yvPfGoDt{aH65I{bw7G#F}p0"
    "hdek%cA;8OZezEa}6BQ{N6){l*mMJ}Me,h7Z|H]u[+UZnv^dZh0HZ5TeytwCb)m;5obF<LbfB]*f2e|R7I,Bv8%OHe8|da7ei#;rSZ]y/w8a3cWE]\"*A{w&b"
    "BwAG/R{SlPei5)@u&w.e~!G<d}mmZlHa!4Uy!?j*r7RFVEjFc`O,_k+of#rOW8AUmB>#+}e{#8AqvyAl=R<:M6RFg?#SV6;bz]3{dVg*}OKh%@kM)!.GU!(z"
    "pkYK=5[c5.@m(:vja3HZDO@7I}iHgze2?v4+gDCXc*!ER<<:(9Tl4,:NB)T0,6JDelbw0wxTGB>s#3Vj(4FD~w&}CP2GPi#r(Wlfuv*Z%QJT8BySM6ah.rb@"
    "U5iH0273>V%E+O,Z7j~j_tfY39AX2J<a8D`d97fRcVS.776f74~Dnqu*lL;MHe.g;qtzZ5=FN.oOI8kYYH@25.F;FQqLrC=OCoeeHuHtN*Gz,@!d3AM3VJm)"
    "<:R#iSVdJsgvxf84n~0_/X@M%gjWIG[7XeK#F37>B~>7IcuttvMfFd/7*<_@*fV,aHUvI2g8%=~Y8ZBkCwA?_d181T|]/N4w@c)!dL(Tu&e[#c\"Q=3&D5B+7"
    "ld~4*ZFryEE!<ukTot3][au.|[3nG0*PYkq:}j5%mG+x$&9C`P8wvfyXB(h/ENnPOOeJ%YZ)dGu4+>As=1#OBX3>Q!doGNM8Dh|in~>t!F[5v?Ugst77NfCr"
    "*vrsmpQP*W|60VE:/;Y0Xhe`.P*,Gdk5Zzyz$#ZP~T[432E88GBz@U^/<nrw}ea/y$&K1B~7QqGZESaokH~xA{NC%+z,8gG38q~hMe<7WPADUV=<zevhm\"kS"
    "K3Hj!NyX#!t,VXP:!7Mk!`K6$[gU2^y}J!ZHZIodxEfe0z}.?ynvS/lt^OzY4W`f\"hSoqE(]+27XgGV0Dz``67_(eO0fNnMC>YW*y2Ru_f$Yql90G6=PBs)("
    "<6Mf*y>cK[z@17Wp5B?U3OfekzT*9*X3!axXVayo^5k{Y8/JRIx`I}jez3#xQZ&L47*at%$W&{C*^P8b&/OB3l^1d58G(z<BQlZf3ztvApMRY71{;#8)i,h0"
    "x#sgTj^:$OTd7x(NEDP*:7nL:ZElG5F0r#f#sYF%R,_c$%%^/Y(:e6Jc&RH+mJ?*^g%LpEX{zkWa0Y*vev;dD9OaCxPOwlC;v!RH=IbYe7*cG9:.*d8S_Oon"
    "$#@./<mcP%RJRs~FawpS9bm_V$CCo7&h[Q].[t\"ys88KZESiBlNaZvwr*w]d}N[Z(]]CjU7:ovoa!l|FraYbMzg2j2t:b9ea@Xx7q]9z`9dr6Bw|h]+UU^\"o"
    "#wT*WP<Wo|J=h`UG,5R=t4$_cPeYb8X[0i\"S^O<WtU]I}O6zU3&0:xZD_veeJ*/jqZz#h5>gv652a,!H>$ewjj}8\"Z8T{~xo7:4#ZLJccrwB#UvBn9nT36)4"
    "A]%fA!<i6_`zqNUm@#LB><?dg#59,Xk^>vae%@r\"|8Jr7cI4V%G6{>caCeM3HhhJ}oE8RixUE]h]EE<3lZwfFNs79X=@^N?f#SjP{B833KYab.0n~hgsCYME"
    "kcJ=hLFd{o>6>q^+u%XM10r4<\"5T@ybYN6DF!=hYLa7HvnxpR<sHGDjff#6*OfhH#PLNKJyoC:q:{!:Ig8.>:O7ijN+_F(O*ZOn(oglG$thG{78IjGXiaPBd"
    "_Y\"Qcc?#>P!?8UCSG}Ue<4SM#C&EWwBeCBa(1_z:vOkK[MJGi`ne6zlT:xs4pZcg=pjl[5j@^NsB<L#4{\"Da@f&v\"Q1Gs@#M^Xg3U&S<Xc[3|pR8MikwOUPY"
    "&@8bj*4L^l)vu,_<iH:u6sl@|kIOxc,5.DTt&B;OwVrClyOr*0V%ZPtYLUZZBaa_sPC8!Bl7!YDq5Q8Ro.F!}MIX)SXCaeZ!=|7uQ;BQTk+B>ui`LdYxe4%<"
    "Ob;k3c0)tP^TvSY7~.@$m<(tazBz3n:%N6pDYbN3^`V$LNi7V|[~pgW`(v#4uu|6:n3DfcxG}+98x*%53f5MgraorHP4eckT=u4kfZ&%CIoqj@%7SZdQKT|_"
    "4dT8w)$8Uic+0YN~4>WOa0WQNP3u)#_1d0L666.L>u@Cjc#G]w~OjHo79?t%hr#?*z:n/l.3SiM,RYR+LqfclYH6FKl_qtgX>GL6[vX6u7:7mdv;(tUmB;z6"
    "Z\"@wgfZ!%w%U3A%V%}\"c)bd7SaBpC;Z]gd9;fZwGuSQ8VTmx~DZa%,S9hz$vh057BWb_HRi@b{o6JiK5PO)U6F8$5lGqA~5wCecL0i@M~cR8;W@nnHeLPeK0"
    "Km%cGllaVS.Ys&+KZu/6>gtI#RUMTbM3\"0>FwVElBgL.t,CWCYuOtZ[00Px]#GC1a_xM;nv,[fIt,Zw_tpx4ekry;=^/$e?66{wPV3n+ZW.[l8heNp36#Kxs"
    "Y2~Ozz:z3B.EV?1jqePmfh5B#SPOonrC%LZax0#7gMU(9jNP{euZv[H[/uSM$Y\"5_D8AVOHWke@+{ag@^4j~Kekf/\"xD.dui+0N!8SRNAY<|u_EP+H15l[kw"
    "A%~vbf/YMS`,zjOH}I~IFZ~+pGx5Zlq[/ZSP_V94dX[f;#hOdh<^o$4]Xy@(qKRstc0w+XWZM:kQn5&4&Dk#++pz+0>d}>*90@|7PeKtC.KMgj:6$m[oSV$D"
    "Z1a5,3[5@B8]+eRdVH3=A;yM2~BxfRXauIM6!m!SH~r,0b*?1fu#O6n8cW7G&muixGzx@u0@>IWwIa<a+M2GvM]8FmXy@%M,%0%63J;e?n6++bg.79=*$j98"
    "ia0b0J}q,:=9;jB<=IDD?Z9r\"@nx9#zJFaWZQOr]mFB1A6N*mtV7:hdqio?M.j<4Gaa5]b/wkGd#0]>iViMC#a;)ag1NsSBPqdTaMN/tmHa$2e]Z1&{7ye9P"
    "tn!1gjKO(lq5vBsl70*1;~IE!Zw,#ewQ)KLR9Se81lil1c)<@:%51/OV5xsw;Z=}DFdV9SE6ClmlI+llvzKq@Y&pG~X7XTq2O)`t=:[5ih6pQbjX%:Fv|lBJ"
    "M.kC=ce>wOJr~oyPBk^+6QJ5+a9v:6lgN.@D[eiftveVK6[2RWdkVvn`\"dukvXPCzOD,efKL?%DRASc5%N_zfLs?edc4dr>yJw/l5cz(]4mql{]M8o[kwo6i"
    "gE#2r,Qs[I2C~WWgZLY\"J5;H;9(T=.Jt}l?b1YO</[402P/\"fd2=vVeaLV$c=viJApmP{Zpc2vHM*cMq{Cq!f*3DBX>=2p3z{)A6qI36kf>t:/x1/?%ZvH+N"
    "Ocoz<KFwpSf6]p#:V?I)i0<rK&M._WIlfc|z@>oq+B<MRO`_0`0?8G^5rRgvQU&l_W\"=PZgcuHMQeXVs*szU_H42I{%59qPk,JAYSYP^f@rN*IaRr6!R10K0"
    ",5$/)4|[SSmuE6:Mv@iL@`iK&}sGH0e2.!(D!4&wrZ?U0Kmq,B`9=il}w.x%9bL9{G]W@8c8#f,19f$Wr0gNaQ[0(*N`wdy6_e[s)1n[lcG2@+.wE6kO!Pdc"
    "+so)O:SzDB{d{1_XacM]Y;Z`Avz7Laojd)!%]:e9<.{dJzG8.d#9{s7.V;C6JCB$g*t]}dvxW0!&5L8D(fAfkS7B+@ZPw_sIW(gwW:9zxp8bh*sPMX3h)afv"
    "Kuq39aILe3do:zf$YmkD%E2]we,w.;w]a*F7Cj10J^dz3HTPL;Y)IG+w.TBhK`kx>u#8Wi4ny8!%v0it6}(z{8g]df?*M6|VU*U7r)wEa9/!6Hlx4iHkYDYx"
    "ce+Q2M3gQ*hO=jv\"E=xVrwMa:7y@co)dl89D4HKT1USH81eKah1&`w+X/xxbWh30c4Ua\"13pM5Fy/5^X?]L3wO5O~^DCgClS*7keeVhF(DtG%!p,d}Dev6[a"
    "b=s6hv3#I8FUHunzsXHG%7jF8L>B%+hg`Wr1iE3:Z6%k=QG#KX>Fb9TF#i1|h8Bi`(CIwglpfNgd4,PhplBXZY:6O&^uMw!Z=3*E.!k6qPUY+J!}#c&b/KXN"
    ")TvOzw,Ta%L]\"HtS/O8k9MGMmXw*bt?5hpOb%DsX#XZ7C[XpePuXNEC]S2ec!rC+5RJ%AO*b>`.en)LoX8Fee%M0z%SG}qnvoXCl&]NVW;U]D:+5v3SY{pFf"
    "k)s/&6G0;L0Sb8&e.LK49.&BhGBNatQOYJ~x\"tNT@<:16D5c</T1Xa.S~O..N*%YZ2?ey5ac.|)_+D8Y/epT)W&MU7?adI&;i`(014SmgvF~SD`Z/4DdCD$j"
    "790j$bWWS}0x$j{I}|gE0]PO^(d?vZQYv4LIHSiYa2Z;#w*10gz#:lke~{GheC70X9JjYzekW2w0!97%pOk/<OIdTx>Ev=Z0#OFOcrJ^=fTIY4;RQ8JNOa~V"
    "X~1)}awY56xNk7vuc`VcN9^;CGhf>w[U7L6I{$v5UO`g_PB}~/YcJ0l,]G&SWP=d[HIWJr9MG9AItMGf/fnz`w.8uFw&>l|e[z,>*k2*Z9%=$EV8Q5#:g8M2"
    "Jxft4lqg(eQO/[XB;IBtnW527UT;*4g<+anf7j(h)2~buZc6Q44jc3omR5U1;0BZYUiYik`S~.p7gJkYEPKF>FiY?RhHdz`72KpH^7~c6xtvB8nj~IDmbe_P"
    "+R[/(4qc}BLGVDBcd#)yBd2j\"L#exMQ%f2n:a85lO1eRB8;dIXaY5nRBi8AQF.*##Da041]<F9(#vOqe(ekijLh*RP^q?>|Jg)^FP1xtTGvH)Z4Z4/v[xGwS"
    "I5LOE3g;{7~/szI4!`Asr7NVcxdX)3yB67#k=YKT:/RH27Sy$vnm*ZLf[(GM%8rdS5H!J9DF\"ZTGd3`1VwHb)]re+QI+}&pG!7XZ.fzvy?ae&8XdIH,gIaWU"
    "xUlfWVHC$8$6E4,+>fM:!!P%UT|8KBBV<[!E6.CG/66t|irz>\"cw(e(d/T7b$MrMMMrCmZ*/P15uU:0$xVVD4Xf:rdp#y@mOBgKt\"dO}Mdp4)IN*SpUOgahm"
    "x4QM:uUQ=aI3hsQrSH#x;dSpjmCx_a!sFn[MdSa9qLC9^VG:\"cWt(?,[YYXjGdoW6woE>u<7<(}.~Q4RccH0(h!CoHja8f.)&IteQu$7)N<r$ruGJIs7>wrO"
    "5jLl*XJ}1,%(t:SQpZI,4{Lrm;OY(fS5DeDEig>hA!5pq0TQcfu=u>H2h0p1%d5b`[6Dze:wHJhC])]5bLe%q0H}6C4xzvbO*xi6Fe!tj`I3(SI2P?Y}nZ0U"
    "~,krF%@/#L@7(dcz*P!1EiQRZQ,>yvt)dzP!=jOF:=elGXQYFnm@+u@L^h7C9)fGz:J$cyW:eH2DtcJ1+c9I;@^5QQ!BW?Zoj0@3G$$fuOwO@Y_oN3|HVp)7"
    ";XED8E|O`0Vw)uZU.ZV,#HLsoGivbur1,NNQkf|/YH_0xzEg:uj]bddTU:`AlzJdF5UkU^gmW,/eHtTN9u%j/OBW%<u0x]\")g1)e)QV{\"Nocu9*vTA5]&cz!"
    "t*kDqmN8`cj5(9K[,:c6jeOBvnOa3:T0JNI,Fss,RVobTV,:&jc8Zg,!Jm\"A?c*2i&U({(fl=ds]*f7BTHS9)V]tLao?}.]4@C3Ky|2D>cz?t|r4>:PNOUDu"
    "#[+!_y[88aAv]8U8yd@_0avZoM=3%L+*Jg;<vHcyd*L!uVsvhd)hIOyUqY88HQ$^DFXaa:xzIS&2g<jl$c=0N3&(O*ZMAeqRiY<!=dls&2S2/=i]Rg}2Z4)("
    "0#{O+{nPuoR}Y1fvfDdFdYC]9cI29XS$MHN6HnNAIAAA>MOXj74NJU78V0:^daFf3:%hWQmp\"aAiZ8$~y+RTF94:m1H];]P:\">eS!LYNebyom}`PE?=@lQ)%"
    "U^/522k:Z]LP>;m^(^Fb_WJWP*c{0HDa3!feX=fgy7,(+gYUhQakNH:^(Pd;$RS)cP5Pwo31kq8iGw@u(aAAQAY4w5.NUn[OP}^0HuDB+tGet,Yg1LJW)Ky@"
    "#7ck!`M6w2II|!EK:_D~Vw>f6cnRhVx#/PxLGJ}cs)MJ^!&>bI|u4xZf+$[;D(B[kR)u[ksHgMrxy/u+t4`PDa5fH6K@m/Qvv#w3SVRh#]=HB3y{Y3m<qP(f"
    ">%\"okJ4ND#qr8zxu=Rxe(*,V53Ks>a\"e7Ep{|$5pdRmR&=_.tX9HF+?L}37E4DRd`#JjGDEYd9fJ6=<aMua;w*zt)jBQ%]ud`)>UdVx{K8kl+l^IEa>/lz%h"
    "j/h3x,vd;yY!2NNj98B?,fC!9Gfde5?1xv]d4a=h)<m<v4G6}Osm;Sdd8RN0K&4O[?Vid8fjA2iYW<I[*PGiAr;NEgg0uvC.dYcwv8ih3kmM::~uANER\"BIm"
    "?wo:*sfd>}Olk]~QGJX0Gd&:OKdu0zs6~q8IuoNXx#uf[l[d4\"n!z.;iXzc)=bmw|WV87i`zzFpXU0)P?vxIf:p)N<i(}EDZ`_Cx6cxRU9Pr>jbPG#PLC;yl"
    "+0\"(_YY6B)/OOhKX:T_<o6;PmcdU^14l_Hr3P~2tLGrDQdJ=p7=*D6m#IsHKA4)Uy0I%t#lQ[_?,ifj!k&z#)HyPvu2l6D)G51;$.St.<=|O:i*$GkC1bYuQ"
    "\"wkDT1s/5d{9gG&c>+6Emf*mwugo*0s8Er]x^o|ReIz*tD\"0B.]O?d#BoxCIpjVQ5rB$|pmUb1N+GAQxGy#@GS:uehstSrzdo)>KbRD;ea.fSEsNI!^uT#Tt"
    "5.|WzXjf]5uy2$q\"3@;9.lnSZ{~7`;nzT|?Mhp#8ph@5V?hQZ*tQ4a%IaxBr+zb#;`Vwt0ZE$hP}{E%.fjY!.zuRH~VdafE$<.s&RUAOoPcCoZ7n0{`Pq1Cp"
    "8d0X<;c:,/Zh$g+aWj|+esg|KNH7{4{maw3lV;ZxrH!C5je]1a%5oO%D@@J8SdC9*Y?\?_d34ykmwDezw0gh\"}X,sN8]0q9z/Pig<HadiJ8x7iQ;:&9pt[$t6"
    "q2$;1(C2vl`PI.bcYMc`/T\"jc!6JojIs+i.I*9vTsO_118kfkcp+{^AkB8VUO`0i_fR1M#H3_(mqPP#jfst,~H*SI!hZ7+<6xXvI+xKU\"xaiw];Rl13~[*2j"
    ",9Du<Lj4~!edN*i+:R==w8|k_!Y>#Iq{DNVjRsE](?1eowp,#CBl&D(kB>Ok7uxu!QdPAzt=Md;a)#f5[#ytV88c*;@Oj&^@|M\"X}(#EBBt0),OswDGsMx!f"
    "m2<K^fKeqQC5T]89~!?0&*bt(m!/ga!jc;!kCi2SC9rcc78qa}4:8*h~beUbmxfeR]2p=r(0DQ94U#j;<ydee$c)?&B9{,3R9fk6B.XvL9HH9k~2`+k;U$Zv"
    "##?n{waa$K[ex]Vv*6.x9AV(nt~7\"fP~0qqQ#HYP,hAvImcrs;8zHD_+tcRmiYiFTwo)k6#7uR}HB*C}\"I{!(VXNyHvjVbxx}m}a0#CR0k;mh[G5w;,)I{2q"
    "v^WCUiX:qY}7Ik}6duUX#:,%lGd%)ap39xl,^dlHq4r|4S}Q9i8(\"(q`</m.~F.:Is{[qk3.yIQ})M%R\"x@DzbXr>07)3P@?iR$wshQtucG8,*w9|W#6<gN}"
    "dzX!#12=zH6a4hFzu)?y[B`7JG;acQg)|Hm93HUm|[AP6ZG5LtEpD[yRK5f\"9*OUAm4f4KHxjc6dyQDkR$Sb@!WeOvBv9oz0.ail<F(}jQ1YlS|zR4e3$ReI"
    "zuxH+KDe08|iO.z*b0hH255q<b@Ut%aIL((nS<,|.lbiBm)iYH90=NYU*g(]h57d/#H#hM0\"|S/PXiY|GM(G2dC+iSVDP~6P`dxNN:ahc;e8zo/oq+E:9I(y"
    "R#/0&|Q8PYzvKI@}$S+RmuC`LuZo*f13..T2ep\"]qg\"ww+0Z>ux7\"XU|t,brv1Y$<<I|^ByDki\"AW|1=PevQ>hwz\"2*?kGC/YQ]sz\"{B!R]3b&e|~cVI(u\"S"
    "WN==`N6gt8TFoeM*U!ppkv5d$!uHR$QgUGR~>7Ckh_XJN[Bv;Q_JPuz7janeDo/LNY,xD,ig\"^x7mqijg6Pj5@UVg}$dq,]Y+dg!Zx<b_1v/y#{dw5vx&=/G"
    "r).<y+zfXKbDe^*gQe2c:[dCLR}i|\"m93/rO@h(bD`W^|SD6(n~cptW`g0!3OuH=R~lE3i`noG*{z6n2~h+B+]HP3c}4KUXt@=?7&jSrc]ul4*gOdn=ELz^O"
    "+0A5Y!6[P6VOMi1r0\"sgR5tev%mq!4>I=j[aE,R^w6q;@8mwJoY2,i_1y+A429^B8agfM*u_rx@@&67o@#HMT]f1:!rz|ahYdlaj^~m_]MFC8RsjyJViY`#:"
    ".4#~RcD~B.\"f]HzoIK\"dH#F7`Y0Vs`\"cg)?fc>t^5,@c)!z1LY8jh!=s8zaDk)6:k%2egPJ.#]HiSHFaGD!p@8tyd8o~u,c/h!kMoKQU<a@hZHDg!8@0&O(u"
    "Ta2Ct)}e|!#Z;BSU*a(Z{:J;((a*F8wm%}&l]w;;c*}MWg[BUm|f8p^90s?u3PJtudEM8UGIC)OGTz4V{Ore@FFa.[70L!Je5<d:EdLHw)e@ZU(x|aVhQ[N3"
    "5n{BD9]j{N6DO5lH{)sG^jo<bPMcmIy.K[=5JPdp*.&Y%%&c:(?VN7{(}krgZJyr|7%j%Q]lwHf)V8U2?.uW(2[Itx7mfV(tTm[jb8Vap}%[Nr)y&3QYPS<8"
    "Kagjv{d|r)SvY!^g@H2cqo\"0Xzr;0^KsCmab7Fw%zs@jd7Qz]d%eQ8$H#6C4md17T8ai3zZrl;;H1Q^Suh\"{5lJ1Z!P`P##E5,~i%`%ja,|#aSTuALkFFBX1"
    "?w80Vj5I+,9iLCz@i&kpm63m%@P>#zDH^+b^TApl.*4PIl1s$RD=KI\"*qIqhFz38li/k;VFW]jaPtuTCOHO:`1~.}Kn:Pz}[lfHF5WKKCTC#Z6J4S7X`y0=w"
    "%9PSYwVxDgbVio{\"EgO1m%C<UTxm/wpgM>e0OMDCjQNi3!uBl2/E9*)6z+E;T]RbIXmU$Yf;pS~v?2~J?<$0n.{$Gd.4|]5h!&mEU<w{D9:vtM|8#tQ<ki?d"
    "hpJ.da<f]~@WG*S$A3Dw>VINL`\"<V2P7_wSip,NiY~m83ZyY=9tlDiYquo}:J6;r~HwAEp)Q~tAnn<>!C1m%hj)jO%G8IZX3Ltjv[#@8<z]NUCn`6F~%LF5["
    "4OU^KbM5F|:!X@oS)q?OjYqob1x(!\"ECF{1SmPJlK*KmF=a<}#TtPin\"_dS8Do=MF*yoVJC#gK,d_8}D]gI03%<KU{.O0lvi7@sJ}0j9vx=}As772Q]Dm|_m"
    "@:%O~l);}/+701w&wEax%EA^;h[.pD1~Y0\"RRd&B5{h,e;A+WwPyKsTP)hItyAhfdMsI3$OYT{IbH^acF.7Vul3*6!LZqNcwCu.zP)oG3q)ZK8>hy1jN({np"
    "lQ@5@P@03li;E/q&309qu8FimKv%#i%*PRNaZ0<t9zL<:*y0wf/S/C!i,dRGEPzYDR3X/Uw0y`v,M($$_jVU@wKi%];V/Y>)171l}TfkkJsIW66Ub%QY/DDi"
    "74USv;.jBN,_[BzOFdByD*E!l9bKE^whR)xDXm4j[5EXO%5{8G[0]!6Iq)om%N`eeecVwSC$98hv#K<gy)~eY(V%3N~I+aegQcm8K3u0^9lkqp:$i551kjl^"
    "o|u^i8[f^^KQ0]$0n9]t*AFQ`IvDUhhF1au]]jo7rgc7sn;fx1Z/\"C:Uk3SxyZBEX0Jr6Y;7KMxURB%%lfh6iq)z?+++@gW~j1IR4*!9!6#6$xMuC<]4t#hs"
    "$|^[dit@}e&wr@_9<BN4l<Ggt185p5~U`IOxgi)^m<+:Q{DM#g*UD*=wC<\"xz1s1fp2PqfeZD@JdK6z4FzSpP,B:,H:;nR(5]`x8Sh2@G8U$[5>6piWRk]e)"
    "Ffa6\"!a[*x>D6ifH{s1~Ye@!ErM?~(`Zt0D5A>n6HG<8Hg:fbN.w60F!slkHKZJ}HI1%\"@4|H;kDwf5dLd_5~uw9KlPO8:<++I\"9qW^ZT6$]2dz/f%5Ux@n7"
    "r\"CgY6MU=6obcyv5Qr:z1RP2fmKn}fa;|3\"@S5V%m,xlMbd\"I~<tOf<9{W*N9q6PTh(~%LO*v{[Q.5>93ptwkc_/q6oHNNx,5WJysy/kICS9oj}rp+q,j1Q8"
    "?;;RTi)CVc\"DFf},SvA6Je|usNY}>;6wmirfJs*akc\"|ztLK:Su8f9q55JHr~;>(o{[cUitC5i3==?]m{ua9kt&dM6S5@e59JVC^,x%P_c2O^Fg&~js71uE#"
    "^.:wX.6uWI\"0+BDk:JE;*?xS8*.S4fxo?0Gr405%RP2wZbb8Pg@%ZTY$E;17$Y&xM=l,nz(7L9DGb3ra)f*G1vaH}uvRdv;ey>gMMfGpseZ),S!E2cT*c6pX"
    "@S|88h\"ZYJ&zEfH(nx{=biREIhD@%7hv#p=NJvHC0oao<zD$Cy5)EsDmLeIF01[y)Y]8ZgM;aD9%o:g%;HO`dpJb]fJ(_H{T/*bL@xNo}p|<:z=$3hSZn3[l"
    "tew\"QX)rFPxI+)h5X|&q9,/hHI$Jz#cp)O@yzG<&%|=eP5:_pR[Ic]Ffq)\"QCK2{n8|lyt8d!%T1B#f|T+k<2a3gMaIJJ:U6T90s_3u0>fy;[%~BE+7@.,Sk"
    "MGaD0G\"us!&tvmH<p,+0uv9LFz!q<Zvjd<qFQMi#]8$lkb|2y2EfC5blAy7|ImZf<L:Dmc%@3LYUZQ+~K}[12/`RR8[}w]XfS[A+9B6HQ6z|Y}%Lv)0fs*Y6"
    "BM9&)aofBc+<s4:j78gjitK$6l?c{)SwB/d?0OygmB.%4_vpE9@vF8+yKM]co9xnn|m!(,Td2Cjt?Rme$Pekj{@bSUz:\"%dVqE+q_]9k:x:I#u8SP9Ji#Oy7"
    "S,aG4:RJ~,3cg,/f?2i.>*n{Z6#kJw{?.Us1*w+4,\"dhCv197F/Mo5q]y+,(qQT{qR*wBa;6`?{mW{v!;o\"%KT7lY;&6u8RsLG=OPh#WTAU7w2\"Cb.~5SZOG"
    "I8ri<%%ryg)YO9]u(><Nyl,f\"6/pZ,[nDm,fJ?Jrn9aYp6ubT6zVooN0@7MG8>OGg8&f0?pz)(epDOxiZ$bX<<0;Q54QO1GXyPZfJN(FKK@#)M&Mf&&L9tKJ"
    "m4A!B/V?0PFgv4P~M[p;,!(u>h&Fj5r:](MAm?{aIu)3)x!tSOkMb1R9LjbhJGa,SgPI(Yd>w{I7ah%g5/JdhzD(b7QP%|#,Ofz\"CtFyXU>1=!#fl@w7(lak"
    "~`vBwleYJ9`n%g;T.?%eV#h7!`s*(+eiG5J(_5`#bMnk*g%!W}q0+)eyZhP.&a:fAKSb1++0lPIj8#z.(lQI7%R`i{V^^,)W|O4G*(JeP49zvmy?hr.0.4@C"
    "Wg6xj^.g4b2,A8a;:7AKDOXpDBxHy6ZFV^kRXDBZ=\"y`[I{!00$.5~7.)L/@nfXlNP*PL{z!mpMz6DN5L1r&iYicbYG.vls)w{dH=MWRSiZ8n+y)WGv6:+(Q"
    "$/<7xiT?$DT5D*#Lbr/cx>Er=H_6@&d*yOnaRc=F@/ySg;i4@sTq:^XM\"/n6{>3q)x^7OctnIGuxBT2#]sS%DrjX0HQ2CQr[yOVkSf>%<q/(zHV6`#HG/^Vd"
    "szR%ysm9f^;74fAJ?cB?f{I#Fv=4@%.?k0A#TZ|ajfp8phv}@>Mr/ddQSdXWWvZ`aID3[x[/)#=,2f3g@jW^3@e6TR*0HNy)!0$&H~:hK]Amva5~vRZT<oMQ"
    "Vew;9X2GC<^5e){=@u/,gg#Z.h8u~M?!nss#U1u`>zJ(>u*6c35aEinXf[MF!*HSaShI9@8!}e84ogak^Bzwigujo!%P#*:M<PRIY2cMe;E0RTf1Hl/lVl_y"
    "e<+(aN|7Yi4j^o>tQ1Z+=7*Ab\"4)Sf8&#5vv`[1,4cTN)N9nACt9ylFgZ/HuN<C7<Y7ud?sEAdc@N|$1I*C9/u4|)4Huc1o*6.bePb?a9d1.{8g&m{ZN(`{e"
    "P0pJ)FP)$28L}I<D6bc=l,Q^~iK9qd/M4(a56;[.a>3\"Hw`#*8#oxou\"^_(aPk(3Ui9I0N\"8uJzSc9QrPe3+PXicCQN8OhcPu3D8,#&6RfBQFFHgseg(mGK)"
    "iwu8+h2)/bW$~uwM(nedfXLXx1R,*9]~RGea!g?BpGq|UND!jxLKW?4Ua;@$4}Ft[Z`wpXE>9f2bWNbN!e~.sUa:XfZ5d~gPL6FmHj1pl?QHB$.6?*IgRIFP"
    "t;/%$eDZi38Z=Z{[C@[f#*EJJpNIm*)UNf%.z|]5OzXELg<+<6rl5HD88oNcSOuUxHW+7%$vp<ox5gjxaNbhgH]2OdnK*}(Uj;S#/~{X>ZN+;eDDTo(!;BK2"
    "sMwL4JK:C=`&FbzGEX=aqhEN:LI(B$vRBtdk{e&lH1)w>2H|I~9aTi=Mz@Jkk*#7zs[cyo2)ax$)>Mpkp<~wEfmBI~KKn008Gp;abwioZ:I*$]ZU,4ROcef{"
    "L9_5`B.Qnt7S*Z++\"1/45BT{u0sx[hX@i.z~FpIK)jKxJZ`?\?;N)%1,9AeLEDfXDg>[F6*fLCd~A/5mX/b*(G4D9x0g7whGS(4B8o{TQDN_zw%AS<z&21D9b"
    "T6^8]f5~#hO*Uv86=q;KK~g)c;+wr^xM3E[lZgB8j1mx508NnN~gSI!?kI3;l1OF]8&v3g;RgZOY=Sd!14k;9|2]5I^t}aUGA]Flwhj\"VI>%H:.Es+C:Wd/("
    "=Dfg+_cHKR/M4Ppf+5=\"q*dE&c+}si(WdHa3t^(n?_l%we9$_i<.i^I^0jI^4>u]Pp77=Oj>42rXa2D+Prb!w^EQ~fJU{P}\"&?M1)63~dVkKT]Il[Bj4re/B"
    "COst_T(LnJ/I_+z;e&V.pOGk:!d|k/ie+O4x3]OU8Rs1l3Zjw]N?+]6S}*Dd*{EvSQ~fc(NN7Xj<19?vl$WpQmze4*vJfJ*HI#Vjudp=OMoH*(L(dCOs=87a"
    "<MhOIkF;u#)RFwqg{!}GP,SI/,Kp[a}fN+@+YHhNhPCYL\"i~vj=l{eGv?ZRY[XfNHn&[vh|!N1#/<YqxmYl]Ii2A1)yb;iH0b,rp0Q#|`lKcm}?urEi6/M#B"
    "+JCe/+e;Q!qEO4\"WOP`ef^P[9BCviRcjl4zIG=s0duXF#`o3sxJT2,:Yy48YaNzi_;/ZdUOdK5PLZ0AeI.<g7@LF(D$@&9NgInk45%g19(q!xceiG^Ka1G(F"
    "AP(BU4WtUbP6Llcd8#f9l@4&)EQd!&WssSDT;P=Ii[vhU}J2G$fHZH47gl?SnDC78BkYgQAz!xImN8efi9Ld3=~d^l~h@6_K`ToN{Pdn>19X6Gab)3KCI|~("
    "%O\"jraq@i@uj.8q/cMx0b,lcS+oKWt@nT,zi!F~+<YEk*8[nr+yudo.1V%\"iM!Zw}Dzl%JkN|t(jeQdc,K[o6DYeE#F/@#NzI^2YR?O<hCb6;Nft0^FSDP`I"
    "@(5l%M?nEx\"j3<JDMm4Y8P\"tzeMt.w:zy)1nt7i!%DfWI~(yfQa*3O:kpI8d$?7Iri*[mNKlCE!j`H9n/:X#b!xjpglS~AlIK).UQ]`8Zx\"h#>4mtlU6LO1m"
    "RsE}Poi<<)+}z2epmw5gN<RD~Ab#USvvepSu=?E1V)xZJ35cdw0fdPca7_F$o#fj*EE]xX*1}9bx%chDl8QiL,P5=MP;9!&r$H[>u)nfQ1v=I%Ce#]~e=yGM"
    "8_:H78!t1o|Pk`u1F2eAP_Ry;uZ9$mRw/T3)]H0+c&?fBQVxPc%m)ay#(S>M3y}zPh:wG2k8gI39q^V84ea7MS%1eeb!\"r4D&;K=GIf,_@na?Bq,_fUJLg56"
    "R$m!knE3[>bX_::#$slj|[c,MeTp~Ll/[#79}y)^\"3[tN<Z%JvGNfH27)hHmX[K[xHFORt(m$[:Ue/T(F(b>l3Q^Kg>G$hhcvpdPMva[==,DOI`)7,4EJ]rP"
    "IdU,BrtLCesOtj}P[>pXq2M(XPC8G;N^>Y]MAZUf{Sf6g4I#OHc`?eg#>2i{R<D8pjw*5zJweH0R,2u`Yj~/=HO%mW$8u\"#HsN9iz60`EPfe9#79>*yOBmAY"
    "Z\"3uta8%qI{*Rpx?/#ZP2bRHT4Yt#Y/RMfnO6{7i/1,)acuI?=Hx|djs~jCih@}9l8]p,MEd{0R8#7UgXbelccZa?0{5fB$7ITg,g;HMKf=ef^WqyjDb<V+^"
    "oOUM%zU!fvoD6w|/Y06)@6C/kf9weh5kAO4Npeu#!fc?#|TPD:c,ay>l4&e+(Y[DfsLk]dt79~G&fR,?&<\"0v,yg\"PIEsagTjYmLC6g!8cS%UpUJ>e:s_I{w"
    "WK?wClCF~W~A7Hq5`LUH93lXTfY;6}o,VbG,wXQ6`?::AY%QikhU%evJifR#)+OVlKK]Ih5uuEtLQvlS`kI|$xNo7:g#LPZhAsj,@hi(&.@ho*E!^j0HV@,D"
    "E1[//(b!_(gE;g%@8]eVNvLRukORA[;i!I[!7?94Js9D)Z:Gp+G:W6`8<MaJS&7GI1Z+~9[8C;u8qi9DpGXHpH#2GtTWOHA8p1(#5f,dTN?a3iV4`cCK^uU8"
    "fc>F*fR8sIb;;BVj}_*8Ce8Yag=!5#SQ:trCz.)wIH38CM\"h$LH^Pk[I\"T|m/uC!%qb6cKLdK<8!ZX&M}uYE(a}/a@p)S$lSSrGx0IW}t;b!}alD|10PufGh"
    "5r~\"8/RIU)p9elDeP8IZ[6|Z:3=SLRPu]xa@(i_zF1<ihs_I~lOgqCJm&?zNy7*YbCM$cM$/$y{}\"xAlL8CU)BVa,R,#O8^yYLRvxJ&fQ*~*i(.SIaClyG(4"
    "]<uY;8cQto#fna.1a&d/o3xHq,Xga4>E%P?5@Q7&J/@7t%5IU*VhX9hwj8>eQ/dv#uy:L8UmI^thma1:.$Eqw?l0w7nR1>SFJ(QjHR`pQbq+@Du<l)HHxsD;"
    "i^*h}T!?0sF;}I}p%s{JxG@;i#Ie*g/Sza6k\"@/b,D!po74fne_1,c2HN%#3~k|:%]!Q3e2__mzHMTLO)TlsyUtJL4hNf]bp=a&iK=j`!%FN1OKsdQwhna,;"
    "i1JN(p,+W8?XwA<7&4>R&dt&ikSJlR$7*h2*~DUMl{wL;v+5{?QM1zH6DT]sEX*]WiP8Gc|mV{d8I7IgvaZlI0/)}}*gmmf]yf6OTYe7y*{8)y)ro$/UpE|!"
    "((#&qfzwdamu*X(8$@.5(byhpzul~;V!ucZX?+kPmfMKEF0P{H79WciFl*V,B<q6nL}0;_aPQkJ:>M,pujb!(v_7z.K,7;j+X?el_I5kvcU.pbg`9Yi6#mm["
    "qNy]VJD*FN%#JsJ7XgZuNPN*F;eO~4Ngs04z%eR%_gf*yctP}aPCsV]M+Mp8{zbCb9%f@z)*Ek>FS%F,\"bn\"(&$k~R2eM(Xj;Rvm_OpfH)T=Vm<@6!au2d.s"
    "1R8:(u)Wj+C2I.^hOZjw2+5*Y9`tB_?00GAzU/sO5HY.&aofx7A2_<Y;5QQl#C7@N8R0h!~n.Xu<~wrj%<|pRy|:\"P/XPK[O!%M;O(.y?vr0&PPf5P*]do%Y"
    "&N:PjK(LjJ)/c0(f\"%#4s,IgtQ\"jojEe&8Ze`_6D3JH1/(d=:BD),O$g1*fhchYCT!4YkPB!,DXIs*xXnqN.@]wYU.~^w~$YQR@3ZQ0V=?CJD5.S#inf48)e"
    "0KguUtWN+7i<\"i^bpGKf8$:{,|$L[lice~Y+4NIvi#znXG\"(C8Z1&.pXNbHzna@klFJ!8_M{OQ$U]5.MIu3:n*w}lN+Z/*|h^oEqM3fCi!bk25g[+z}<n5?p"
    "j210,Z2fDwmEgo,Mi!0r2~_.daOfu(G.GN_BUP~hO&}uy]fpvQAlTm_`I8F<u+Q]t4S?xP/f7^M\"E*Qr.0Ty~ton7E_v+gj:TNk2dM5O(Z_j|J#Uaes+PRZE"
    "z\"Nj+Ogj)TI$JBidB#%^Bc+EH8bf]Y2|U<Pv998ZwL!qbX$;l)PB8uh{WP7iq0yo&i{BuS!Xy9yb]teIM#73J_DlSmufnSH</K2u8NldcbDrIrG19+ZL%vSN"
    "{DKidDePB1]SIQ2mX!z1FBd:Hv`VO45|0D4f!`es!1Ket7br/gq=7X51;!.ivSCl0]OjUc,5se?@7Qz2Fcyo_w*;f49t>&iKQEYf@\"xo52>!j1E3|d\"Bvf]]"
    "XfOR?k,D9jER?0UDiL2G6e&w~lH=)4xv.iO29,.do{bP~Y(+/z@D#e[)SYH\"FpYC,PTbP])Fioa0%$\"c|9fD5FAASq@a!n_DcV:puT+Rs0HKy%Z8<=]?/3FD"
    "^#nm!p=sCYbtw{(#((>d6JtrL0]>kU9LS6E_rknvW?(iITT%\"(G~t^8X,Il/pn{gV6?P2j2p^}&1;6Y43t=E;ZiMIdX<$uyMyt*^NozY}B.8B+vPIyyBm**l"
    "Q<5?uInAuWAAzHYmc0_7&YI|UPJ]9I59:GDWlR.,Dk3(4mchmNV#=wdgFyQ81IK!~R},abXx6il?jFf7^#l7UvIHSuNuIHw!?5ws[W?[~h*:sKfE&j!R{6:N"
    "2Pwo_:&51%1A31EC/Q!Zi/tBzXA1M#s80tk*2akeA=Mi4=+#TP{0NQrTG=h:6!;h7uXwC^YfZ_57u)ip$N<o?CiR~7<139}yCJ_n>8idY.#ZYHf6/8{vhoIZ"
    "3z!e5q0\"dnx#@@D!NqN$9xr2a09r2>W96/awDY{0tv3zX6|8AD[@b9a541u4/=q;\"5,Pgfk`c65g;*}Qwl>~K$4lT;RzDJ2@\"W+,CdSy}eQrBThR;T1.MNd2"
    "XIv0LpS8Uf#,hk+%KA3PS,Yc3/4.~UP?N89WJKUd~0u667Of1wmf%DE1)2;hj^PzhZojTSHkh7[@9PxlypuHPP3ch5\"a<!SiQaJf2PVC>yE$E9C1et>H_fi:"
    "!zey\"BWN1vzgF94G(w06yRclPS~{3Xy;6))ana$S5,>Yk1aI5=+o2G5Vl8E5xl6I&h2y]G@+x7Fl$R1q`^0HFR[s8Dz1^tJJs!6+6[}_`w&ibQbFj9c6:P]F"
    "4(!:p2D2k6oM%c5&E8ad4>jtavzHBN2q%8TP&fq1Z9phRPzOX]=emCdvKF{H~9CkQ?On4]qei!#1BMQ%vwrf]?NH!uGk^7rsmh5J;<Mf_+kS{N&qh8*f3E4B"
    "n/Ke9LbdPi,5:i]H>..$SJbp<lXf>];`3NkpU9cb#G>UWd_yS;+{(g>8>apgy3pDkQCv1!]ddA_ThR_D5Xh/yoV57#.Muw=.PBn`|;h.I.nHPiTPwbU2j`PY"
    "A;tPAf{9os*i=d?4+0h8UpAmge5ClkkEoNhO5dm*$*p,l0]/|=I|,xS]JiX|EyH3+H:8nuG5T77z::Cr?;bbqt~kfh;t8qE{`:v9clsPW&sG+f@=4&m,}rqx"
    "^jr9>_dOKYO8HiUT+yCd61Z0_K~kM]l^7jhwq4qE|dz9$zOV.s;RHfl%=77>u\"4H$L0u?]GMYME/((bXH=+Z;vwi~1\"If&_j590epQB!FB9c{,8)JE%@v6Gg"
    "cF)drXc;uQ^2u*D4j,ce3%tNaUsjJldh[*H~BdFTrQ^SgXeKSroG$69RL%um`+Bj&TKzMFb6:8eQSl.M{!:eI7y<I0gmgP_gNle<U<ES=9NaLuw%&U}:~hQC"
    "q_+1lEHi:ELo*pf{0Q3exY)*RdF<F*gga0TzCxncRS[bfCnHZ!lczu1i7RxIa)B^+N0mZ]bg&Dg/B(Zp68pfrCjS,ilxP()eE{2HiCRe0S`PU<0{IQ=vhI|2"
    "V2#<8&o\"|hH(V*C#Rt9YP,uJ6I`5Ug;!S6x]3cT`Dd+Ds:|7jqx.>.coW0l;b92dWb3w,hH)xru]LpM9\"ieNYJ9R_:l/dfZn*@c[rb$!~^qe3u#83fP61&`!"
    "`0J$bBo6D9;afi#P1qFK}BOQw<gAIKz0u]chRF42b,Npq#EV\"1p+<D;;;7c+px_Iy7ycq<q:g`_o#PmaA7,fW:Of_$s$CJCQ!a>Z)>%4g`keC#?l,a}W}fo;"
    "#%KSkGn*/aWd|CHsY^>#w9TzN0f3K}{1[(F7B#<#H]\"X&3_Kvea;dRck:FP.m`^0|%eYPv+LIlojADIZ6==@8Qjopw1i1]!d4#O2O1Fl.,ig=)Lt:!fBuPo5"
    "iZM$*f/0J/wC4n{PSE1U26E6?VA$?Rd2JETb^R^c0(K_md`BME(ii0GU{TUSL6v|Xfz.}t&zL4|T50Ds@D6ji9tvMk7G804uKRI~kl`G!(nd}n>+UxOc*6f%"
    "Ya#Y#!zbN_4/j`DHA:[vJ3>1F.}hY;DaLF$jFQ;t{`~/}Rb;Z%OQ){%=`wHhh,vx5=sYQ!>\"G>dI9/um3cW%1vQOj@bR]ww?|{k2`dG6USpx1|?,UX%.xT@5"
    ">#}Lb_YgVPK:Ce;$%jTm)4.w/f{EY2YAmM~bW/}8O1QY.8xX`e3B2I>:Z2#tk#Php`^;E#Oej+Qblx[h{`8&nx|#iO,y~k11Xd>0{0k.e`Lb3PCf5j?s=}G6"
    "w8g2sbN68l/1_)>II3jKu7oeIUB>ev+@INc4wz~p&%b;tvK8reY{VE[ZHY|BJfq*_P7Y&=~{8Xy0;6+}W9*Z?lBN0U{HyZi{vPhI1E!d7?!zh+7;ETp^+,=k"
    "@*)aC?nj0O6qi5vb7GfI1(|/&~j3!D=kP(/;,(cNhQ|TLKM\"BQ?]mcYU<*seW6b6=c.7eR2%%ed<<8J)R%pk/jOZ#B>y>SYSF~,r<%SMI,e0*JmgXbDEqfIu"
    "U:&:Mk[OI5Mr[BJ:X<4oYc{N*Sy7yc3``n_5u*y8%riN$)&iF:o#=~6%G]b+Nh$S;wZ,O;?R+u&lxu%D};_%;#(Gntkaai8%CYQtf;nR<yaB{&,i(1N56c;["
    "gOKa\"gpR.%APJC#9_/Y.MNk,\"1.*.W8uM6;Z|itcBmyN[u|P9:Pr!3{\"4aZj%L9SQr3*86<sat*]VG;FK9ygu4S6maXcF$XJeC6MMRxwfi<tOr{Yg$ISM7PG"
    "*,og{#lft46Ha9Ft+dxocaeHo5zHuFW%A8vhcZ^FxL!#+R^nbykY]R<Gs4X(vPSN@+eb6f~7%ixjk76k9)C*YM4H((~##y*Z=l`f%8;l<Fwj#R]tLu#){!s1"
    "Sx3rB#27G^oWZ,vR|tav|QFsL]@1.zrI<T2{RpZ*`vUi,/$uE1)j:QMqC=TV>iw/l)L;oH+EG^dg1dec<[c6]Pze/QgX(]PI.)G:EToYZEkb*5:$|H0jd!1c"
    "YX3(<D9:s1P5[J=1Dm7GmZ5e$(_ovNul6Bsgo`$I9$/RI|%Edlvg>EizJ!z#UPqO2FRuC=CJZ8/bZ3I)T^<UP>E6(DiNJODfahWCWXq<`4Z;,:~8|aIifyN#"
    "O!jp+Rxi1k?HcrB0:#?[kT<So7Qeq&geiC\"0+8ei:x%Y~<$1Jq2wDjb?|wNbFdfUXa6SbQqpZEx0FMcyv#cI2aJzdxFON!rVo)CCkR8i8b2PaGqz]%@ant^:"
    "dlOjUzP5Lr{u7S^kF)qT$zUds*#tlD+|L^3j?+]4jvwS/M!Zu%c:MXJfm4&YBc[nBm)i{*u)hjm{oR.MVUi!~\"F8jZL1x;zs6pZ8_;kgHf@f{00/BJ=L5V(N"
    "hhV~%zOFJk31,a{F(;G,vIk(q]S~cKlZ>dqbRjHF7iJ!Oy+xCerzM0jnPZq)gm5xcjFO=H)WXN|OatMLC*z]o1]%LxI,t|_8zilD9CDpSp/E_ik3bDfMBe()"
    "k4w#9#r^qVpHIxM}8:hOQmc72Pf`Wd0!/`G6?#klBjkYy@DKB;587gG98|6z#1f4o_wcVU0+ugkDqj5nT*bS,oX>\"jR`C/s:8m1t0jXE&cp@@25=zHHQ4iJA"
    ":)PiFEBeH;HJv6Pv,!.om%]I8f=d@#<kTWp0Lm.b%0U]{TsHV4xb:Nh;ylNJ.%pdCsm^XE@jE/Jrojy{bO<)I}(YJ8!IT+u0xPn!lPQftDHU]f(H%PYox)9|"
    ":w!dh3f=<L0&iOkhA~=fvliYp#t5g(H+3zcf20QSGA0g_H~Q#dzmB}^OG<7)6gFD8@yONl0=h;t;E0cS:2Wl%xEg*cB0ZLt.V{ZN6c2{^t,dlY_PTPv:1`~R"
    "=0560UVAsl.@aR4r`Y%rpX$dW&`;M;~dvD$W5+WE2~6j0S(ikD;$|\",EdT^itn=3RpIRqoxI>BjooHB#1vm9E]k85cTQ%uIkI;QI6f5cc@8Uje{1JdzQE9~,"
    "bfuBSDTyl6YO>i#!OUtz\"d5z%%_DD;%wQgG+aQK!4YcR=oBQ;g_!Z<j9Co9Y1nfxWj[J=]Vt9YB9/l9kcd7GI;A)[#z{(SP,{g?[^*I3sYO!qv2NMgV:?/v*"
    "]6p)`5dx:e#1=n/dWN~7;bon+M=UwIy4~zruW%?DOcrxAm_a^S@#lq/<#XKu&H;9i4)T.LXOlc.g<\"(lAg!eo60:FgR~bmBLMPSzxZ0jo5@uPiRIdX\"eW&EG"
    "Lh~[!lki(v>MWAXMr;[)ik>FXi8w`ewVu3K!qe8N2z:NiLca@;G5CUYK+x2Z{j/?VvCi`Bg9U6>V.~$G$HR!M+\"hu\"{GqQZM5w&LAg7II$1?laUU.D;d4!1k"
    ">}VY~8fw_b=Nar/0c/vlY)gpel0ja=Vv5gC[xOH1[YstCB#I168+#ySzLPtZY*T&MYzYuRQ[S>xv;U|ez1uKwccYewAgi(fh)(90x7zlQLe3k`/10/Y2Z[,L"
    "x]VcS.E6B?NC8OMm)D#Lu]]0u*1d(m~P6lza{+usW<GTT#?eP6VvbG!<61kQsbg!n8YeMPsV6=Mek6yQBg_VW,3:e8O4gv@PM8NlVva.;[rYw8)fJ.`C5zO1"
    "[+V#y/kH,8xi:t!EF!0@HTCfq1gL||[0`osA?<v~cN#8]iu[g[m2;0J)5tmNRN*OogOTW|x#+@`!]u]5+sASuf`41dg]!@Nx3cc0(dy](j979s25mS;UEH<$"
    "AyypyEWmPfi>6A0Ik%&;_7?n<bT%OEki8]G_l2Ze#8e48Hyu<wcfN0+Q!**|8+&gL3,ZXT+Hu986;21/qi};o/KC&5cp,OncxB,[q)m#>!=uXK8@\"<<d\"y@Q"
    "r>7jd8Hfy9Yu1~Uv#83vCVD;Y)*:N;d/<IwA}j}O+xIfRuxz+1&.IO=rKlT^jlx;f/KYO;D6tW5EIMFB6IE!!CKE(q!DCfu4Yew]i0*!1k>xfR:i*H%7IIxv"
    "SNz+=WL6g>GK|ji6hnl.(y+/(1<*SW4nB;E]bfm6r`uGdpK5Zr>FSO{!!el8B#$f|WVEnb1u7l>!v*ZN7N&hYjX,RfK)6SGt@_Cm7l_z>ESMb#>!ymcA(+N]"
    "T^&lu.n/l/`#eQxsM;DFL`10e6*`GaSb^]Wb.+nB(paHu!lf`.:mZo`e~7$8pB`_UwWc\"wf~1ZE$\"Q\"yZ@:^1)a<l(3J)Tl3w8%eWN&Lah~:48>DXa7jR5KJ"
    "Mz24%5.+&axh:y\"Al/&M]P}aq57;{fvdp%dx0Q.#RPZhI/#BB17ob!cjr>)l^D`dK&Q8na5/8+KjHC~el9@HU!m2VAk^bp`P<f3VgO@T=j4#!n:%j}u241])"
    "<CH=\"}Jmhc5f8CUf{u?7=^{iV87GCI|7`H[pZp089kT?/7ApN*SQ6Lm5BR1]q;X!j=@cf?qPGiJxg>EKI;~Q$i]R\"/eM2eb&Lr%PWbJPZcCyF|hcfC!!\"i]V"
    "Dm2JJH#%Jj4_;#@lsgO>k:m@TNEM5r9MYD<RsfO8NNs}`PhlCf1ul|+(v#ZQD{((Vip,1<O3jv9o.4ZE/b/C{/Y,leERLeq%+]9?k1u(gQ:kDQpCIjQKI>Z`"
    "npM7~\":]quCeVE0f<:t#gvK{{QRxk?Kz+w6HN!Ok7;:#pmjjrHqD2=d@\"P/MkDtg+i2d34I:(GQzhx(hF+#R%18:>8%uz6i!0za;n!2w<7Xb+7Oe;&/zm9[S"
    "]Qnj4HE}}R`e657L~3v^owOa|wKwa030XPd4?{he.ivIh$Tj.H,S^OofbDenjj{#uQ,2Wd<=;Ol0a+rJ/|9jIxVdW]gW2.a$cS)N`kBL+/J2=1aSt]{uwa_i"
    "+_G<i2d6SSuwYP89K]?ef&W_)Tx^`,^b;8Fn?*Z;O9Cv+/kl7?eIP56e>IfHqP:fO\"HSYcW)<c%7ZBDJ_IRO8i>,vx~,|uJ!{rHm7(%tK2[(;v#y>gJ,9jP|"
    "}D6No;Y7zWSx]I1lUy*$H~]5fi:]mgk)7Nx#Cvq7bYjK!X}O4;#sJtnt=nO,8e}U52seC$YOsuNkjY\"\"N^!a\"<$eRY,j$QzvwXu\"r*zEFehES.FW#jOSwW\"J"
    "pG8GT1R%ZL5x8E]a(geXktu4iYuO`1VM$R~qP0A*Lt<rbR&8)M<){U4u6Hl1aaF@NH%GLeN!p5&cS{D^RR&{=f?}ipk8#Xi~_`SrLHH7jV%P7+z,Qhe?M60G"
    "u#RS+oO[2(i`R;\"(DLF^8|3+Zc[Kqzs4nN/8vxBk^._<4H(zc<ePl3Z^MdF^o>Ik3i17}3$r{J02t0h7^9:eUU>l@ksyZz3+NT\"4/pA7*f(%:IG#Z1jZ}Pr,"
    "8jTk<y&1j0.Ptwy=XJX5dHR!\"C$yUpN,HgXSdCQ<!{HRxPCF{Vlob0YpKa){U{FalimJ>|vS*#hL8QDeVvoo4eN*&a.n9E<,ihiB?kL3f6@9zl.LnmqoP<v/"
    "Z,*g7VF^3dJ$vp.}2jxOGp?6$)|/b<(&4$^@iYYE[e}Hq7y][BSRCc*EcdH8n1n98YE^M6F^2i~2.mg/jp5SCwNEM=!G7I?.uc`z,ZaaBfSCbo^fZevO_n^]"
    "jr,G2/D&3t;BpOPEjh!/IOAIw{Q5Dl$jiYR:ue.6lzj2v&_O3ih$iwd>#jQR<u/}Ph1UHD`3f7YajV:,nihyJ7g&?juP+kj{]b>!b2f9yW)Gb?r8SgvQN,Fw"
    "9HvS,/aiP_m%J0(&5Ht4dw]Z:hnw[7j&8p9!BP10yCAg6zA##Zl@9/,wlfL;M:4ne;OR<y*sbqaa_G0/t,H37|eD9g5iXxZ,w?iRHu8j7wK]SHY1wU!Y<#cE"
    "&ew=mc8u&B;7oo)zAS~D}Ip$JhtoEsJ8%e[EU*|mp*[M}r#GVo6]uIvxWoPCU.QO2gtR{HBb!dlOqw|\"3aOzua)jf|gmK:]BO6N1WBXi*RWfIz9,S++ga8Df"
    "O(pDyS]S*6iQnm0vb]YfC4R3]J}8@aBjenL=7B3607N&~9*fS,t1O*]ind_u*aiguS]oQY~Bj4EfS9v_*t}dZ3>GXd_k6,Ygw,,Z8?FT?MJ?e2KNw2uf?*Mu"
    ";>x7Q^ig|NX8eO#Mp6!kLK~pAP|H@!RhCs|B(amb?Eq(IK&0f!4szaAkGMr1$+=9WA|os:o8}k:JMa+UyIu%v[n:3LUP$frP0FM}KTt8X0C~~W<!Qep5Ow$C"
    "6@CP9a,7NvrX4Y)8Ha}Dk4x2#HU!Tz@vX{!]:a_B=SBpyjq!gx\"=sNuUj;0)*J)G]16leahNo%HDa;2O4P:Vu%?UO:f5fX$&#L[ZXf[8Ym5nd`l7p2k^9:.%"
    "9IE)L~@PG]Kx&bE5HJ^F~SV#)+pB>_^t!Fw+q2bLg?[a%F%oZ(8U3HRRNbtE,Z=\"SxfaJpt,[*E*SSfTVglFqiYFV/@4YnmAH{1OKWX]:^&zy;/%rL8e,nGm"
    "fff\"nC99f,S06#oSc><_wE_i@+aQP}I[bSFceJ.<lJ]dX+w&z+jKo7uc9|93?*L;,P)Y|a]OW5G0Q8@SFjS{iC8hG+}uP}d`_!CU2R~DiJ&b<!,10GM~8]|i"
    "f6K.R^4*cOc2o3?_GPXf`)%L^/]T87XeP1nJw+^SiR9Zbe5d[w:0},Dxl$Gz1l\"b}yT`;kR{tP5YYrVCGu&<C$r3`gW%\"lxib6V?zsk6#!QtF4sg:R4IiuH="
    ";>BX\"+=i_l1KOYG[88<iOp(;7zOHC+vtnaF;rP%f4Muc5z!c4Q]SixP_?f6:u#iI((zIH,Ka/xQm^MXe/QjmKVBez]6GZz=/NF~I3ECd1,;d1sg{5RcslY<>"
    "\"7nH=u%LvCg{(,$dYBS;Q*VNaRsf145WGwq1L:h[CZkwMEZRkOl]m@+0Z!]ZsrXPh5_:1)kAd\"t,)%/;`(5[wf>gZP0hU5K=y#CT8P[sRYyIHrD/L+D=g#H;"
    "|k2Ye<#R{TD{*P*X@7].%f$f(yFt(mp^T,Tc@IJ{pLa66Owx3&]bEuI<{&6)Hn_1&axgukdXK3{)LSGn<^z1~<\":/6?TLb]I&,piK^/bFR[d5OmN^]%[)L>G"
    "P/U$jDq!Dx}dZeV?@rN6TS5kC=W1<i(:!6Q:Afn^LPfcKIl|t+HH1NIXmhdx(G/G*6WC7x\"1zwjiCW8&W<X;H#9jl0TJ$iQe60[b:BqAlNh!8sls`PgXO1?+"
    "bN+g[_z88e,$NXIwOvU9Cp87EgP:[G*4BHRfHzJ8CfH`Dtul+HdT,vRA9bK~hP8f}#h7ss/#08,@8IA|V?zdfpfByMIl8Pug=s#JhCJCqM2x|6y&m`8zY88o"
    "d7oAu6W!)s;Ga{0?N;U5;d7e3SEP[h*u+);Rtp67\"Y~A%k,%?H_4/`*$S6^+LiuDD4.DOClL`i^q*]Md@:V+ewpE@gGlVfE\"$D8:oX9I#/ZX@v)LH8Yi7Ga7"
    ">k[@<#(x{*$yX5?H0)YSreGs]lhj[9>kSfS6)R7qydyIVrCf]1+KMYsAu6yQMtk7W/$Gg1G+f/DAC8Cp)!Rw$(GMu+0I9!oa0+]1jE=iu+HZxBsjeKCdL!g["
    "%%rG+8E!r!J]Lanh@ve0&8ydOO6cm`o5*R1J26uU|tFNrx4a?I{H6%I[uPJm\"%geadz014,3mtlKClNi%:4W${3j\"9*gVA%fSsE^ng2[jN?[%)T9cs1Esg,R"
    "$//,=#Ik#x;Z^d=/vumQNv`8!t)T.5=fyd94I<]m*qbPhZ2P?B6_U;QL{eYj2cd5(ec6XzS/G]zw:jARzV>*00v8ZQhkI+NMzI42265k?n@D=UoEN\"LgZrWz"
    "m6^d+AHK&Y}Qio,m^io2A<m7jz(G;4z8oa[L#<l/J[W8wimFVch`FfS8/V]~UUP^<gjK.mL[|Hr7a3}bllO:|0V(^F,9j<;OofUMC;p9.u.E*MpQY/S:o:y0"
    "!iSM|BpPygtXI+cHhNoRuU$7;A5@(Y4iCgy(O!>jJPjiChsg.<4Gx)A{z^AXI6dex=BT{5@@d!_U14c9_RNfp76.APUUGxcesBPZFwF$1PBv2dn+boXJoyg{"
    "j(]W+aoY<|?pOYB$dL*3h.yI,wHfB3$EI6ap&avd2!3[[Msi%KGk4rGfcXhe^#JHaB@BG^$fRO(4aa^dv8UlaV9:_RI<r4j,r;zmGm,cR%eZ,yhe#PYGtADp"
    "Osyl9liGslG($dFPC!nKxhh]`HG1(BQiS.fPJYjKXsK35@kQ0zJgA[}\"Ex$ceu>BcO7@jS[9&Ozbm)de.,^vJR,E[7sfIYD106TvTS]v^e,GwXt0o*|*re&4"
    "n,?i?C}p4+CejQrtDCdK)ife/$zD`A{$kpC$oXD{;,)O9eT${OTZONl+vMP,0q4n]twS/XGpv7x)QI|qMS:kktZ,7WaN%!M<H;XNO:g.isrGbza,XZUG:SDE"
    "Vgj\"8T^.ylqI@!}+G9,Z2PqhxI\"@8%<#D7igkX<N{!b;g%PDT/TN{kkk@IR2FDcN28sxy%bkRJF<;/tB,:/4uEYg7/DN1Z_5\"QguKFS.BBwGg$eIX\"q9DTfQ"
    "yfx4^102h1K)FHZ|Jb[,@ca!P5]<WeQQ^h(KwuZo/b**9rYn$c@O~R_Y1y7%be9R%VWpWCvU}Ie2H(e1$Z0aPiY:sy?yFNu6ehn2M%=?y1>0)wpEsfQ]vg}6"
    "T*,kj6UO|7RMsU0G*<0%!]r4(x3P=k_a.m^fGv@Q>jval*T,bI83m}!V!x5lvg>P!viJle8Qn[6Wc9g,s;T:^%iJxt%aYh`@{EO}Id373k~UxOki0IsmRJkG"
    "P%RC+fQ!lkSM1{}Q3Yu/=n|DPIE)_>ip17QE.kJ\"^e$[R,v;f*jBU2N68ahgq\".D\"/YrvH56:Eo|QUh]qf&~+0{,de;48w9899d5~H!o3d294&kDki)EKbHd"
    "AY^9wgl.SbLdG<)(D9j+NU98/gO<wm^AJukf2*fz[?ap>]1h!Hl]UMwpG8dwhUyo+iC1R0fn+N>+u,dgd,G8|${H@9[2ONFlMP\"13c(R)z~1Gx1fI8?JEwq@"
    "u8Le[s!q:D1dI%is?yep7]^hcEAJ^$K{(9Wt&Bt\"W.M8bf7%7NCP{M_P+~ua2W^f0;}8BHbe7EUa@cDCiT&knN?8wwpEQ0drU<l/44^G{If8rcj!8:c>7@kO"
    "lW`0xoDSr,c9+keo$q][^d2e3<GK9S68L6zqS&|OVfB5p;##u*`ZNa<\"+h@ut7]fE;^JT/BzoC{fPgECX^8H!NX?|L,f?<41O:@>|X.S]v`Wir3%+pMYlR5m"
    "CR9K<<AH)6J3}n<_@7HlRYmH&1xj:8[d8v^VYra;T6?n5Ebwg,,i][j*{7^@$9vY:R?0c5E:z8Kk3ts0[w5e$<IOc07SISmo`8aDyiUe$%Ag>fV{ZlIhIcYG"
    ">k@jbSlBiRYj@wuE$,>u}H<S{]NU`ous+(TN.7W0ds5w#Uqfx!^lYKg3HEAi&YlS(PFp(NT+jD=,mDj<0$;Xxv)E*aSc?1<q|HJee!ec`_~{a`+<c9/hYH{B"
    "P8[bt]SAQAAAmi.93mS9]kZzl&tX7Y#9VhaV;+D=;fF[aAlC;{;{P%V;;uTu[Gy1M_[3titYl99i/Wr@NmLI0$u<|C%lto{=d;c}3_Z%wm5e]0{f1s&6PO~."
    "V4W1`%#Jyo#ld>g3^.bmiP`yz;MC!#V*ULlS\"Uj=r+DJlmpmYmBtUAuWIfN6$OVt*M%MWRk3Qb1ioe|99(oX%=w[5gDbOHI!GCjO8mA3il=O+zk5V?v8K;}]"
    "8lohIWLRU@[PZl~0.m=/?zW62$uy*xm+6hjO9,01[i$!svvqg)6ziI+8[F~0Rzs7if$yK^I:SHeO[zQ)P7X5fGK!GQZR:_2xcf)>QW<my#&O1XkD@u|OVf:%"
    "+}tSY?\"+[g?G@JVT7YsO]/JF(]&UB:Nt~D.6{IUmVdobCLy~)u&QT&;|I53G|b,wz*d7qOCbOeN;:dgX\"uL8D5CdARvGV2gzPz^{!ENa?kA}+M<[d*E3/qSF"
    "nZ1?B<3y]igC^Bk7#cN1dsZ>0jS7*IyxYv0]1H6t>$)DJG@]xi?L(QKdB$`3tH1@Yw}qDI3:&.\"xK)N8mgV5lfx]g6|6i5vmKTX5c:p#t(sF>n9wYboXrKKd"
    "zpN4>k=<}ju]G0~uV`N1Xbt,@h~sI2_$@!:9#tza)<.%DyT.g>auj3=DySVjU:/[(d>2{m+F%;N2p/{)CW,6X%Zw3kBNK7PrrSf6LLl8q\"3/b8+XLm&I2NgC"
    "U8=4Z.cEjJ^0J!/5UzH6M8Saa~?ZzZ0SgK0u]d>a(l,HK!CK[?[1yDde=_G<NM&0dT]gZ4(MTJ)<+vL|7>64}C$h]a^}G:Ej!Nih+J0C:q}0W%3[.a<Pq8`c"
    "6)#%iCTNg#gt(W<n3D>Ib0r~9Ib%{@3fatc:,w2H}Q8h_fDlDg`0Iy3*H|tjblwhJByj:!@zrP]Ol46q(?5F].3lz22jQNwi5`ECdh:jbOa{EoElW57GI+jJ"
    "8}fKDm*j4OJ7Z7Z;9N%T1@k#lo</C#;nH|mf,ZHguBIp>}tBHQ+NL2_pzo]cs;Mk%P`Ii8sZyb*ixUOTVOCrqW\"jk)t.^01PLh?BoE/ZtO0]PH\"@8Sy,e&e)"
    "n`<F2z#Lp_[BexCa#{93Ai|5xELYaJVv>cl;hv0s?V:=3k_fjh&wWt(@Q5CEJgFM0G&;Mz:c!Y%L4EEh&\"oAG$p*$[SZ0PpeE[hecO3z\"VwIGaJft(3JEGC)"
    ";6+W^t~r.!5S3SsZp0>0]t2:|mu&E2<#^,1d\"}fJjv>oZNx5;WyV=!~eS*I!%ZTY>agi,InRg`.)ESuCIb}{.f0c>&=B(G<PzD$m~evsW^DH!3Ve{B:~qXne"
    ":i:Q*6zLZ]6d+2\"QK:~!z5C5v!mAqmoZ6Z>DSN`HMClPkuz6WWc:y:j+]I4|qm&YKdRM#c/dQ61Og32JSoH5[;628$~[,SyEEc(ZA;u]]jAN>c^!7!d}x:x."
    "D5<bDUpP@fG0iISToN3!je#+5qd52F{4dz:hj3Bxgb(Z4W*RFeQJAOAL@0V:kHRyGI2KxjQmXg,135c,6jeR\"Ryh1cVah=%Y;ND2G3uxbe[`gO5nQ6mS^R+%"
    "AYZr4f#${AjY{m?u}2}ftEc9`/^;;0$Q*^p\"oNN9<ORY#Xh`6dq22Gz5&+zl)Wx\"7y.myUC<~+[(\"0;+NlgZy[npj9z*?76vn6hxHox;k(a>)m1chllcs(iQ"
    "~$M{07yi58``UM$:Jo>04XRNWm#e&!F,1++B_I~Vc;G#ga.e0)CYsb3=3x_euAkn3JI`x14#!s_(w4wZoe&&j\"]1vGEf}9[tE^CN+7:h?zrdivhN?!&vxg!k"
    "[O$Ir4Y]x5pmPPHk?ir`t]9SX!2lqRXJ;%ubv6L9ok6@T76hBkT*|oRjh!.!AH1ok`H1v)hd(2%/Ul{h|m$pE(f67O02FR5JNl~yQ9kw7}st_8[Zo|P5L*g{"
    "XPGTw#z?jGd1O8:SBJ9c^NJl6]?xYa6dBQ1GRUTiW8&cV8DX<.2jgazZWE5GQ!ie,PLc`.0C(O.Ha2EyIXP.7]kX$kwuXV{:Z!CdwPsN\"Lhe$3x*i5c{f.;h"
    "P>pDkcJNxJcL$;@_&tjd0ng0d7>Z4PUbUBP%@*OY/5Ck^Kj}1JLbPvxj^D6&u]=lz\"Z$m5woucT1DB5H!xJEHk|M.R?rz*>Rwfx}vUBPB;l+?%zmmY3[)bl;"
    "JTo+6H`88K@(JG.Ri2m2I0oHeKe,Pdub,ML!j6F3Fm!%b9\">A/C7rfr7&qL,qbliToORkpAI@[#z<thl]:~0^R)WKG_[iiV{8H/RA$#!>e~AU?9<J:v4p%)Q"
    "*jMm0Xl,PBW>%#XOx5n2iLd,B1s&y6b>/=N^/fLIL@q)cpq3jfnGP,2zO0o/X=|E=+R8ccgzvJsEsp:8|WJAe].E,lSTWy?%x=WN22rth}q^A}M0l7{OED)q"
    "9P/i1EDY/*TYP9(ox8NUb:#0W,T9i2Up4E`dH))]2+0*fSzU~Qn~0X=;K9jh5U]BYPOex|18(pK;$Pso;iN6Rwy1!(Dl|_Bl!,:jyMd|_^(@NRnkPS63W8JH"
    "`h_O)WhpYD[hXXU62zU6}9HFO%U8boWc?w3x7e;+mE/l2YFP9B\"#=P=|9=3vkM$dIjoETGPzw]aj1=#BCKA@CR!QS~4D9G|;B&?p:0>_sm\"RY3Y21GBjs3Ap"
    "CpAFDu;<y#aEDmh0/,1f`33p<YFYW7\"Ize+]I5X.M9&Ua):_DbVaU2|57n2Mv7!]Oy|{g`GY,7!@z{Lst80YnIjQU^/H)!F3c7!K8)%zUzB(i55j]w}h)0{<"
    "[vhM0Oic946QBBS:l&]23qG)6k|k@y(1{$%Hp8n8<Q4J%luzI!;Xo:==r,WRPZ3)[*We_8^x<,0Pycz<:/?5|XMwpvFf?\"kvAk5!U/)&4+~x`k?Z`hs&fR?F"
    "#dWNX}1l,f@w];z/H~TZnHa]NWOzES81X;G!6wSx6(?REfo&~#=4=gOPQg]$V,bvjNv9~w:h![nJvFI2W\"ka]}L606Ly+Z284U]1dwF7)z&SWEMb=DeMB.A$"
    "`L~z_PdEr2e;o+Zz]WNpia.e\"IsKB?MeM!&xVYwof56e(w*3t}Jli^fcV+IzF:/Sm86zNcdQ,D|;B$p=mdFG;6YWk))]`yd0R9LIZ0@uQrif#(l7KRGU[PWk"
    "8\"CxA!ba2c*#Cy3,kfdZvfoyEyjJ:uA3O8MEhL$RU1cvp9fSXb!P*bWP#xnqkYS5FpF)q=>!U;J2135EiOt,\"fT8eUfcy6KLEVZ87{/Ds<z)K8mdy0}Z|gUs"
    "*?chuj/6SF#{{w0)xc>+}O[sKz)74fMl76a7}@h7|LwLNnj,>zPw)wPC0H|CIbQD+#:[}?cTYRR@ozW5VbF<0Sc!<B|D3U[veZNy;dQOItx052J}3c]2&C#l"
    "um}+Sf_5VX;3#@45LlfqV?`4{e#%YKW@eR189f2%4uP})@HR)UlMP_(<?,Yk^np|dYdZFXGg9y%(R{]P]w9Ek!)DoJG52E9IOG>O]g?kl|I<S*}!3K.D*yx!"
    ";d#*1rF(Y?tYCRr,7*T,(B[Oxwvmk<H2h1j9fL*DL]\"@vhFC/>VV2#P!ocL{5(X2S<D!bTjT,LRQZfw&f5i@/0i87paRG~IdQd2*GKv*7E)+Hg(/v~{T{uV7"
    "!x=s(#:!51v/A<|KI~=PNfgEGsbhzppN~I7+A*2GR2.yR7~n0jAbvi(r>E$uw*jRko94%]Ioo;F$<$7!+EhP(Z02&}.R~oE8KDna3vXdg;C%9?jg_=h]^cu/"
    "{J6_ATzSUzWClYErte]#F9},TR7OWYF~eEL![uT9SWvSrA.#txheBu\"Y)8Evb0$w&%HG2?{H)0\"S)mS%yCgX4I{)7nZYF6#dk|$ktlt<ktTxg#Ce5+we?P1K"
    "ojJ;36=T*YLg}OCHn(8q|tf{OE:jM;xT*P@i63D45M]b\"!R/B:VVtYO6wDzfUXIu:rVN&!)Y+xrtDaD0,8`7Y0C)9,ggf@5T|,OSa!J6f{vIBdszm/zt6_m!"
    "{wOZGJ2UtL&SlRnRQX=td}^cT)~D5Rs^fm$a*W*HiCdHZ5UthsbdP:^1I;gg_+`BIb|hv4\"I6_Sj$Q{uEj#x6D#1Iyzf0@Lb7l0aCa_Ni`wM,OU\"UAJG_m/:"
    "D7/YI|)yy]r:S9]u=]<+wERak_YWZ>Y;V#rx9AuFW3?]kP7G)]j/5@h!}yUTIgQPc03!L=xve{wP5f!cC4I[a0.8Rk^et6C=*ex$8YuCC):lGj?_$OyZkY36"
    "6MDWxBXr}1)({{l@G?eEuhM9H[3uFv#83c{h!qJ=!ecxRfSmztwDCUb7Y{L}G@TS,MBg4W;wzIX+{OAJlfYaFaf_/rO*yp18(NW=v,6t!e}+\"e^Z}1_Z7V\"z"
    "Q>7nqHgR1r%Q8wMBOd(6^%KenRQ7.cBWu3qe2{:5mf}Hly7]C<89[zb4Q~<wain8y@{$^d464T{J{VW:t.yJ)w3d5/%@gk\"4?/k|.@YG+Nni$eVPN0LhdV39"
    "j!L]ldd)G<>[he33(UBM=H2X_c|7Dl>*e{Sw7Xe1V,J[1*y8Wawz.mc2d;4<EUxJR%nO%iYZlXcJA{B!wZ1o]78]~:MuH~%<b\"dCVPDmdMdKQ5KHV;dRNLdw"
    "i8#dy0)aY2/0mQ`z,^[b!R`I^*?,4HLldk.e|85rcok#A!nLgH*}]qB=^$UE$#.4Dx~U?B,h]m^`F!?J!Vt0@DTJU.s!r!Z3=aGbyif~=*z*o4=4e/Qbro=;"
    "+(.8C8[Bt5+cPu,%H(d*C8ojcf2Q|//Hszfj:!3q)8SgA<bqwSI$3Mgq2B|/{qo1?:,Pce$=2E=gQu#R|Ta;28JgJgWp2G`GK:h`PCVU28Rj=L0SoeS;t6^Y"
    "JM.T%f[0P31|sr^=wPAf6<n~ZaajV#6N;ugYUrPH3*,%gPRR8,_c80{UDD\"#&8;N=kBLA8.fv:m0i/|k]D`T&BOX[yi@;NaLil>n}7Scj)Uyvvc{#+pb69*n"
    ">*u{@55Bx_pmy)[1*&79Gw}I68SfSU~T1G%#5O*sh}l5^tTHq%J5kDj3T8qgn,YWN*JjS6QEVcO08XjGCyFZ<IVN6E3gl:Cgz#$@/7G92ZM=(U`dd7BPF(%4"
    "Uj5k7I9yRA<R;w|(+o5|RUYx2W5Lfck;jdBJ}8aV2{HPLcY*CMP`vAup,5,rmF$3DdVdWzXPdIRsCxrg:3OMIR&*.R)=Zl.$YMGJon;RkW=8)a>X66<qKR}:"
    "BKFtjSOH[cgHo/4kkm[8/,|c_Q=]{H1HG7/u[p=Jyi^y)sG\"3pgX=@*5eY`EQBQXZ<D(G&Gdx<mapghPtSdvI$r#pLni>%NM#1S![~0$t/`l9SxR}W#Ps;%5"
    "km$,~WqX[y?7nrmaQ%z^9erSzVtU(G>7\"mO/}W1<:;A65[toAX<a(SHHrA!XXM$fq6g)/EYRAxtVotk\"JZ#!afx3MoXKBXk,*gbYx.~OVNH7Ku%gjLbdAe!v"
    "fRtFP]:P0g|\"N<9Kgzw:a48eg&}8\"+(eY)a.S$.0J7|t0XaD&%9e5*c&(Zgp8[Nfy/%;H*v6,9v,#fKGs`A;?0+GZH%E$+ih/w|~vl3@,7PphsTV&OD1Y*gK"
    "l=pfk]%cy2R48BjpS6M0m/hy&iZfc#`/%<._A][kOBr4+F%0pQ$1*8Q%_7Hc#5u!36t<oxvlhE4[h&sYO9ck.n<U1?FGjwLlzpn0TmvfxO?/x;<SA3s~cs.Z"
    "VMF0174q,3vtDP4lQvm)nx{SrNWOrq1D<i&cOyk4itQ%*aBfP>M:rq)S(5hcc7c;Q:/;r%T1~[O{O^(l[Z}RYa:BYP=v4^}WcJRI=!BrbR,B672et9AmO}Q;"
    "BRS06hmS]!kcy+a]zgj*axDi/i?<n96BBLZYgf11{t3fQ!1BbhA9[D0WK4L|w#FedPgN.fy7iiry]3O@mdSix8Uf8rv)dQ,u96HRP64/pJRf(8TvhpF;I,qi"
    ".0&}atVv|QEE@DqA.E?[xhzwSo7BR68P>vCx1Vn2Zd|!%7C5m!{XTa#_=vp)c#~P8Wp07E>!/;kuxxz2rf6+YeA8i@q@<B?5yl.3XJ_hb/g.iSiMDzi,mV~B"
    "\";xS)Ls#L{a+?nfa9C8;~H50gDTm?WoXA[^m~@JQ?By~^.$z#dww\"M9L$+wE`Zz5M]$iQ;i7umtI/5?!5:/1bNtI&@67)ZWeh7L:H{j7p?8I!r;Ae+}dAGt&"
    "W0p0L9RiTu32PrS<L&H/+9;rs8Hj4VKI{A6U*fM/x~~_oAv`h#!p.HB4)iSf}1xj97F6U8BY?s`3Uaf{UOtpfK{DwUM0su$Q1T#j%l7f@CNSb7VSe#VkxE)l"
    "oD^:}*/(jjS!=];d/,j*J[XuZ5dkm1>6p)|<44WkIK$@+Zhj2EDt}m(Mt771E_X/poVG\"/;N((&|D,)hTD,U83?p*8v_*dDFhoG2Pca)YBL]i,ogn,$2IDVN"
    "1PCGdI$;|A~7%jtK<VyIG6345d}L<=Fu}dg!DZv&&Lpx6Z)HA%+wDen!VjWtUJW)lG|!(He*r<^lQbr$A{tLc*V6dc7qFy;!5y4+,pQC9n|a(cg&oe)W+*A!"
    "s^%FwbZ5]dss2U7BzHqEEU[I.xW\"e`m2B6\"Q8rCX#7zZzyT97iUvlP^t4Py>Lr,2+,/ti/MzgOQa0/gW[MUH~OJQ/ctabM4d}kXJ^+Vw9,cflD_yL:AvQ2|k"
    "Uf0IUd{e])Fr:%=d<v,hwQdvUM+ubP;CAAAAf\"A"
;

vector<unsigned char> decode(const string& s) {
    array<int, 256> d;
    d.fill(-1);
    for (int i = 0; i < 91; i++) d[(unsigned char)alphabet[i]] = i;
    vector<unsigned char> o;
    int v = -1, b = 0;
    unsigned q = 0;
    for (unsigned char c : s) {
        int x = d[c];
        if (x < 0) continue;
        if (v < 0) v = x;
        else {
            v += x * 91;
            q |= (unsigned)v << b;
            b += (v & 8191) > 88 ? 13 : 14;
            while (b >= 8) {
                o.push_back(q & 255);
                q >>= 8;
                b -= 8;
            }
            v = -1;
        }
    }
    if (v >= 0) o.push_back((q | (v << b)) & 255);
    return o;
}

float fp16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 31;
    uint32_t m = h & 1023;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s;
        else {
            e = 1;
            while ((m & 1024) == 0) { m <<= 1; e--; }
            m &= 1023;
            f = s | ((e + 127 - 15) << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7f800000u | (m << 13);
    } else {
        f = s | ((e + 127 - 15) << 23) | (m << 13);
    }
    float out;
    __builtin_memcpy(&out, &f, 4);
    return out;
}

struct Reader {
    const vector<unsigned char>& d;
    size_t p = 0;
    explicit Reader(const vector<unsigned char>& x) : d(x) {
        const char m[] = "A058Q4";
        for (int i = 0; i < 6; i++)
            if (d.at(p++) != (unsigned char)m[i]) throw runtime_error("bad q4 magic");
        if (d.at(p++) != 1) throw runtime_error("bad q4 version");
        if (u16() != TENSOR_COUNT) throw runtime_error("bad q4 tensor count");
    }
    uint16_t u16() {
        uint16_t x = d.at(p) | (uint16_t(d.at(p + 1)) << 8);
        p += 2;
        return x;
    }
    uint32_t u32() {
        uint32_t x = 0;
        for (int i = 0; i < 4; i++) x |= uint32_t(d.at(p++)) << (8 * i);
        return x;
    }
    float half() { return fp16_to_f32(u16()); }
    float f32() {
        uint32_t x = u32();
        float out;
        __builtin_memcpy(&out, &x, 4);
        return out;
    }
    vector<float> take(uint32_t want) {
        int mode = d.at(p++);
        uint32_t n = u32();
        if (n != want) throw runtime_error("q4 shape");
        vector<float> v(n);
        if (mode == 2) {
            for (uint32_t i = 0; i < n; i++) v[i] = f32();
        } else if (mode == 1) {
            for (uint32_t i = 0; i < n; i++) v[i] = half();
        } else if (mode == 0) {
            size_t cs = (n + 1) / 2, ss = (n + 127) / 128, at = p;
            p += cs;
            vector<float> scale(ss);
            for (auto& x : scale) x = half();
            for (uint32_t i = 0; i < n; i++) {
                int q = (d[at + i / 2] >> (4 * (i & 1))) & 15;
                if (q >= 8) q -= 16;
                v[i] = q * scale[i / 128];
            }
        } else {
            throw runtime_error("q4 mode");
        }
        return v;
    }
};

inline float gelu(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
}

struct Policy {
    vector<float> w0, b0;
    vector<vector<float>> wb, bb;
    vector<float> wr;
    float gain = 1.0f;

    explicit Policy(const vector<unsigned char>& d) {
        Reader r(d);
        w0 = r.take(CHANNELS * OBS_SIZE);
        b0 = r.take(CHANNELS);
        wb.resize(BLOCKS);
        bb.resize(BLOCKS);
        for (int k = 0; k < BLOCKS; k++) {
            wb[k] = r.take(CHANNELS * CHANNELS);
            bb[k] = r.take(CHANNELS);
        }
        wr = r.take(ACTION_COUNT * CHANNELS);
        gain = r.take(1)[0];
    }

    array<float, ACTION_COUNT> forward(const array<float, OBS_SIZE>& x) const {
        array<float, CHANNELS> h{}, nxt{};
        for (int o = 0; o < CHANNELS; o++) {
            float acc = b0[o];
            const float* row = &w0[o * OBS_SIZE];
            for (int i = 0; i < OBS_SIZE; i++) acc += row[i] * x[i];
            h[o] = gelu(acc);
        }
        for (int k = 0; k < BLOCKS; k++) {
            const auto& w = wb[k];
            const auto& b = bb[k];
            for (int o = 0; o < CHANNELS; o++) {
                float acc = b[o];
                const float* row = &w[o * CHANNELS];
                for (int i = 0; i < CHANNELS; i++) acc += row[i] * h[i];
                nxt[o] = gelu(acc);
            }
            h = nxt;
        }
        array<float, ACTION_COUNT> logits{};
        for (int o = 0; o < ACTION_COUNT; o++) {
            float acc = 0.0f;
            const float* row = &wr[o * CHANNELS];
            for (int i = 0; i < CHANNELS; i++) acc += row[i] * h[i];
            logits[o] = acc * gain;
        }
        return logits;
    }
};

constexpr u128 U128_MAX = ~u128(0);
inline u128 sat_add(u128 a, u128 b) { return a > U128_MAX - b ? U128_MAX : a + b; }
inline u128 sat_mul(u128 a, u128 b) { return (a != 0 && b > U128_MAX / a) ? U128_MAX : a * b; }

struct Input {
    int N = MACHINES, L = LEVELS, T = 500;
    long long K = 1;
    array<long long, MACHINES> A{};
    array<array<long long, MACHINES>, LEVELS> C{};
};

struct State {
    u128 apples = 1;
    array<array<u128, MACHINES>, LEVELS> counts{};
    array<array<u128, MACHINES>, LEVELS> powers{};
    int turn = 0;
    vector<int> actions;

    explicit State(const Input& in) : apples(static_cast<u128>(in.K)) {
        for (int l = 0; l < LEVELS; l++) {
            counts[l].fill(1);
            powers[l].fill(0);
        }
        actions.reserve(in.T);
    }

    array<uint8_t, ACTION_COUNT> mask(const Input& in) const {
        array<uint8_t, ACTION_COUNT> m{};
        m[NOOP] = 1;
        for (int l = 0; l < LEVELS; l++) {
            for (int j = 0; j < MACHINES; j++) {
                u128 cost = static_cast<u128>(in.C[l][j]) * (powers[l][j] + 1);
                m[l * MACHINES + j] = (cost <= apples) ? 1 : 0;
            }
        }
        return m;
    }

    array<float, OBS_SIZE> features(const Input& in) const {
        array<float, OBS_SIZE> v{};
        for (int l = 0; l < LEVELS; l++) {
            for (int j = 0; j < MACHINES; j++) {
                int off = (l * MACHINES + j) * FEATURE_COUNT;
                u128 next_cost = sat_mul(static_cast<u128>(in.C[l][j]), powers[l][j] + 1);
                double nc = static_cast<double>(next_cost > 1 ? next_cost : 1);
                v[off] = static_cast<float>(clamp(log10(nc) / 15.0, 0.0, 1.0));
                v[off + 1] = static_cast<float>(clamp(log2(static_cast<double>(powers[l][j]) + 1.0) / 9.0, 0.0, 1.0));
                double cnt = static_cast<double>(counts[l][j] > 1 ? counts[l][j] : 1);
                v[off + 2] = static_cast<float>(clamp(log10(cnt) / 20.0, 0.0, 1.0));
                v[off + 3] = (l == 0) ? clamp(static_cast<float>(log10(static_cast<float>(in.A[j])) / 2.0f), 0.0f, 1.0f) : 0.0f;
            }
        }
        u128 prod = 0;
        for (int j = 0; j < MACHINES; j++) {
            prod = sat_add(prod, sat_mul(sat_mul(static_cast<u128>(in.A[j]), counts[0][j]), powers[0][j]));
        }
        int base = LEVELS * MACHINES * FEATURE_COUNT;
        double ap = static_cast<double>(apples > 1 ? apples : 1);
        v[base] = clamp(static_cast<float>(log2(ap)) / 128.0f, 0.0f, 1.0f);
        v[base + 1] = clamp(static_cast<float>(turn) / static_cast<float>(max(1, in.T)), 0.0f, 1.0f);
        v[base + 2] = clamp(static_cast<float>(log2(static_cast<double>(prod) + 1.0)) / 128.0f, 0.0f, 1.0f);
        v[base + 3] = clamp(static_cast<float>(log10(ap)) / 38.0f, 0.0f, 1.0f);
        return v;
    }

    void step(const Input& in, int action) {
        if (action != NOOP) {
            int l = action / MACHINES;
            int j = action % MACHINES;
            u128 cost = static_cast<u128>(in.C[l][j]) * (powers[l][j] + 1);
            apples -= cost;
            powers[l][j] += 1;
        }
        for (int l = 0; l < LEVELS; l++) {
            for (int j = 0; j < MACHINES; j++) {
                if (l == 0) {
                    u128 produced = static_cast<u128>(in.A[j]) * counts[0][j] * powers[0][j];
                    apples = sat_add(apples, produced);
                } else {
                    u128 produced = sat_mul(counts[l][j], powers[l][j]);
                    counts[l - 1][j] = sat_add(counts[l - 1][j], produced);
                }
            }
        }
        actions.push_back(action);
        turn += 1;
    }
};

State rollout(const Input& in, const Policy& p, bool greedy, mt19937& rng) {
    State s(in);
    for (int t = 0; t < in.T; t++) {
        auto m = s.mask(in);
        auto logits = p.forward(s.features(in));
        int chosen = NOOP;
        if (greedy) {
            float best = -numeric_limits<float>::infinity();
            for (int a = 0; a < ACTION_COUNT; a++) {
                if (m[a] && logits[a] > best) {
                    best = logits[a];
                    chosen = a;
                }
            }
        } else {
            float mx = -numeric_limits<float>::infinity();
            for (int a = 0; a < ACTION_COUNT; a++) if (m[a]) mx = max(mx, logits[a]);
            array<double, ACTION_COUNT> w{};
            double sum = 0.0;
            for (int a = 0; a < ACTION_COUNT; a++) {
                if (m[a]) {
                    w[a] = exp(static_cast<double>(logits[a] - mx) / TEMP);
                    sum += w[a];
                }
            }
            if (sum > 0.0) {
                discrete_distribution<int> dist(w.begin(), w.end());
                chosen = dist(rng);
            }
        }
        s.step(in, chosen);
    }
    return s;
}
}  // namespace

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    Input in;
    if (!(cin >> in.N >> in.L >> in.T >> in.K)) return 0;
    for (int j = 0; j < in.N; j++) cin >> in.A[j];
    for (int l = 0; l < in.L; l++)
        for (int j = 0; j < in.N; j++) cin >> in.C[l][j];

    Policy p(decode(packed_data));
    mt19937 rng(42);
    State best = rollout(in, p, true, rng);
    for (int i = 1; i < SAMPLES; i++) {
        State cand = rollout(in, p, false, rng);
        if (cand.apples > best.apples) best = move(cand);
    }
    for (int a : best.actions) {
        if (a == NOOP) cout << -1 << '\n';
        else cout << (a / MACHINES) << ' ' << (a % MACHINES) << '\n';
    }
    return 0;
}
